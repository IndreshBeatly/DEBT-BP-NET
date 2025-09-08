'''Dual Encoder Beat Transformer - Blood Pressure Neural Network'''
import math 
import torch 
import torch.nn as nn
import torch.nn.functional as F 

# utility functions 

# positional encoding 
def _sinusoidal_pos_encoder(L:int,d:int,device):
    pe = torch.zeros(L,d,device=device)
    position = torch.arange(0,L,dtype=torch.float32,device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0,d,2,dtyep=torch.float32,device=device)*(-math.log(10000.0)/d))
    pe[:,0::2] = torch.sin(position * div_term)
    pe[:,1::2] = torch.cos(position * div_term)
    return pe

# pairwise median rr
def _pairwise_median_rr(r_idx:torch.Tensor,fs_div:float)->torch.Tensor:
    B,K = r_idx.shape
    hr = torch.full((B,),60.0,dtype=torch.float32,device=r_idx.device)
    if K<2:
        return hr 
    diffs = (r_idx[:,1:]-r_idx[:,:-1]).clamp_min(1).float()/fs_div
    med = diffs.median(dim=1).values
    hr = 60.0/med.clamp_min(1e-3)
    return hr 


#-----------------Tokenisation helpers--------------------------

# Simple1D NMS over time(per batch) , logits : [B,T] , returns indices : [B,K]
def nms_topk_1d(logits:torch.Tensor , topk:int , min_sep:int)->torch.Tensor:
    B,T = logits.shape
    idx_out = []
    for b in range(B):
        scores = logits[b].detach()
        picked = []
        vals,idxs = torch.topk(scores,k=min(topk*3,T))
        for i in idxs.tolist():
            if all(abs(i-j)>=min_sep for j in picked):
                picked.append(i)
            if len(picked)>=topk:
                break
        if len(picked)==0:
            picked = [int(torch.argmax(scores).item())]
        # pad to topk with last 
        while len(picked)<topk:
            picked.append(picked[-1])
        idx_out.append(torch.tensor(picked,device=logits.device,dtype=torch.long))
    idx = torch.stack(idx_out,dim=0)
    idx,_ = torch.sort(idx,dim=1)
    return idx

# Gather variable-length bands per batch along time.
def gather_band(x: torch.Tensor, left: torch.Tensor, right: torch.Tensor):
    B, T = x.shape
    bands, lens = [], []
    for b in range(B):
        l = int(max(0, min(T - 1, left[b].item())))
        r = int(max(0, min(T,     right[b].item())))  # allow ==T
        if r <= l: r = min(T, l + 1)
        seg = x[b, l:r]
        bands.append(seg)
        lens.append(r - l)
    Lmax = max(lens)
    out = x.new_zeros((B, Lmax))
    for b, seg in enumerate(bands):
        out[b, :seg.numel()] = seg
    lengths = torch.tensor(lens, device=x.device, dtype=torch.long)
    return out, lengths


def crop_mean(feat: torch.Tensor, centers: torch.Tensor, radius: int) -> torch.Tensor:
    B, C, T2 = feat.shape
    out = feat.new_zeros((B, C))
    c_idx = centers.round().long()
    for b in range(B):
        c = int(c_idx[b].item())
        l = max(0, c - radius)
        r = min(T2, c + radius + 1)
        seg = feat[b, :, l:r]
        out[b] = seg.mean(dim=-1)
    return out  # [B,C]

#----------------------------- core architecture --------------------------
# conv block
class Conv1dBlock(nn.Module):
    def __init__(self,c_in,c_out,k,dilation=1,pool=False,p_drop=0.0):
        super().__init__()
        pad = (k//2)*dilation
        self.conv = nn.Conv1d(c_in,c_out,k,padding=pad,dilation=dilation,bias=False)
        self.gn = nn.GroupNorm(8,c_out)
        self.act = nn.SiLU()
        self.pool = nn.MaxPool1d(2) if pool else nn.Identity()
        self.drop = nn.Dropout(p_drop)

    def forward(self,x):
        x = self.drop(self.act(self.gn(self.conv(x))))
        x = self.pool(x)
        return x
        
# encoder block 
class ModalityEncoder(nn.Module):
    def __init__(self,c_in,p_drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            Conv1dBlock(c_in,64,k=9,dilation=1,pool=False,p_drop=p_drop),
            Conv1dBlock(64,128,k=9,dilation=2,pool=True,p_drop=p_drop),
            Conv1dBlock(128,128,k=15,dilation=2,pool=False,p_drop=p_drop),

        )
    def forward(self,x):
        return self.net(x)
    
# Landmark heads block 
class LandmarkHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.r = nn.Conv1d(128,1,3,padding=1) # ecg to r_logits
        self.f = nn.Conv1d(128,1,3,padding=1) # ppg to foot logits
    
    def forward(self,Fe,Fp):
        r_logits = self.r(Fe).squeeze(1)  #[B,T2]
        f_logits = self.f(Fp).squeeze(1)  #[B,T2]
        return r_logits,f_logits

# Adaptive Beat tokenizer
class BeatTokenizer(nn.Module):
    def __init__(self,fs:float,d_token:int=128,max_beats:int=12,foot_band_s:float=0.30,crop_rad_s:float=0.12,tau:float=0.15,conf_thresh:float=0.4,p_drop:float=0.1):
        super().__init__()
        self.fs = fs
        self.fs_div = fs/2.0  # encoders pool by 2 
        self.max_beats = max_beats
        self.band = foot_band_s
        self.rad = int(round(crop_rad_s*self.fs_div))
        self.tau = tau
        self.conf_thresh = conf_thresh

        # fuse local ECG+PPG features (128+128 -> d_token)
        self.fuser = nn.Sequential(
            nn.Conv1d(256,d_token,1,bias=False),
            nn.GroupNorm(8,d_token),
            nn.SiLU(),
            nn.Dropout(p_drop)
        )

    def forward(self,Fe,Fp,r_logit,f_logit):
        B, C, T2 = Fe.shape
        K = self.max_beats

        # 1) R-candidates by NMS
        min_sep = int(round(0.25 * self.fs_div))  # ~250 ms separation
        r_idx = nms_topk_1d(r_logit, topk=K, min_sep=min_sep)  # [B,K]

        # 2) For each R, softargmax foot in [R, R+0.3s]
        tokens = []
        pats   = []
        mask   = []
        # HR per window from R indices
        hr_bpm = _pairwise_median_rr(r_idx, self.fs_div)  # [B]
        for i in range(K):
            idx = r_idx[:, i]  # [B]
            left  = idx
            right = (idx + int(round(self.band * self.fs_div))).clamp_max(T2 - 1)
            # gather band of foot logits
            band_logits, band_len = gather_band(f_logit, left, right)  # [B,Lmax], [B]
            # time grid per band (0..L-1) shifted by left
            tgrid = torch.arange(band_logits.shape[1], device=Fe.device).float()
            # mask invalid tail beyond length
            mask_band = (torch.arange(band_logits.shape[1], device=Fe.device)[None, :] <
                        band_len[:, None])
            mask_band_f = mask_band.float()
            # softargmax inside band
            logits = band_logits / self.tau
            logits = logits.masked_fill(~mask_band, float('-inf'))
            p = torch.softmax(logits, dim=-1) * mask_band_f
            p = p / (p.sum(dim=-1, keepdim=True) + 1e-8)
            conf = p.max(dim=-1).values                # [B]
            t_off = (p * tgrid[None, :]).sum(dim=-1)   # [B]
            t_f = (left.float() + t_off).clamp(0, T2 - 1)  # absolute foot index in T2
            t_r = idx.float()
            pat = ((t_f - t_r).clamp_min(0.0)) / self.fs_div  # seconds
            # 3) Local crops around foot from both streams
            Fe_loc = crop_mean(Fe, t_f, self.rad)  # [B,128]
            Fp_loc = crop_mean(Fp, t_f, self.rad)  # [B,128]
            feat = torch.cat([Fe_loc, Fp_loc], dim=1).unsqueeze(-1)  # [B,256,1]
            tok  = self.fuser(feat).squeeze(-1)  # [B,d_token]
            # append scalar features: PAT, 1/PAT, HR
            inv_pat = (1.0 / (pat + 1e-3))
            scalars = torch.stack([pat, inv_pat, hr_bpm], dim=-1)  # [B,3]
            tok = torch.cat([tok, scalars], dim=-1)  # [B, d_token+3]
            tokens.append(tok)
            mask.append((conf > self.conf_thresh).float())
            pats.append(pat)

        tokens = torch.stack(tokens, dim=1)                             # [B,K,d_token+3]
        pats   = torch.stack(pats,   dim=1)                             # [B,K]
        mask   = torch.stack(mask,   dim=1)                             # [B,K]
        return tokens, pats, mask, r_idx                                # r_idx useful for debugging/HR

# Beat transformer block  
class BeatTransformer(nn.Module):
    def __init__(self, d_in: int, d_model: int = 128, n_layers: int = 2,
                 n_heads: int = 8, p_drop: float = 0.35):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=3 * d_model,
            dropout=p_drop, activation="gelu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.drop = nn.Dropout(p_drop)

    def forward(self, tokens, mask):
        """
        tokens: [B,K,d_in], mask: [B,K] (1=valid, 0=pad)
        returns pooled [B,d_model] and optionally per-token features [B,K,d_model]
        """
        B, K, _ = tokens.shape
        x = self.proj(tokens)                    # [B,K,d_model]
        # prepend CLS
        cls = self.cls.expand(B, 1, -1)
        x = torch.cat([cls, x], dim=1)           # [B,K+1,d_model]
        # sinusoidal pos enc
        pe = _sinusoidal_pos_encoder(x.size(1), x.size(2), x.device)
        x = self.drop(x + pe)                    # [B,K+1,d_model]
        # attn mask: True for PAD
        pad = (mask == 0.0)
        key_pad_mask = torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool, device=x.device), pad], dim=1
        )                                        # [B,K+1]
        y = self.enc(x, src_key_padding_mask=key_pad_mask)
        return y[:, 0, :], y[:, 1:, :]           # pooled, per-token

# head block
class Heads(nn.Module):
    def __init__(self, d_model: int = 128, p_drop: float = 0.30):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(d_model, 256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(p_drop),
            nn.Linear(256, 128),    nn.LayerNorm(128), nn.SiLU()
        )
        # demographics → FiLM
        self.demo = nn.Sequential(
            nn.Linear(2, 64), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(64, 128), nn.SiLU()
        )
        self.demo_to_film = nn.Linear(128, 256)  # -> (gamma|beta) for 128 dims

        self.sbp = nn.Linear(128, 1)
        self.dbp = nn.Linear(128, 1)

        # Optional per-beat heads (for physics/aux losses)
        self.beat_head = nn.Sequential(
            nn.Linear(d_model, 128), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(128, 2)  # [SBP, DBP] per beat
        )

    def forward(self, pooled, per_token, demo=None):
        """
        pooled: [B, d_model], per_token: [B,K,d_model]
        """
        h = self.fuse(pooled)  # [B,128]

        if demo is not None:
            d = self.demo(demo)                         # [B,128]
            gamma, beta = self.demo_to_film(d).chunk(2, dim=-1)  # [B,128] each
            h = h * (1.0 + torch.tanh(gamma)) + beta

        sbp = self.sbp(h).squeeze(-1)  # [B]
        dbp = self.dbp(h).squeeze(-1)  # [B]

        # per-beat predictions (for optional physics loss)
        beat_bp = self.beat_head(per_token)  # [B,K,2]
        return sbp, dbp, beat_bp


# --------------------- full network ---------------------

class CufflessBPNet(nn.Module):
    """
    End-to-end ECG+PPG model:
      - Dual encoders (ECG/PPG)
      - Landmark heads (R/foot)
      - Adaptive beat tokenization → tokens with [PAT,1/PAT,HR]
      - Beat Transformer (2 layers, 8 heads)
      - Demographics FiLM + Fusion → SBP/DBP
    Defaults chosen for strong accuracy with good stability.
    """
    def __init__(self,
                 fs: float = 125.0,
                 in_ch_ppg: int = 4,      # [PPG_minmax, PPG_z, VPG_z, APG_z]
                 in_ch_ecg: int = 1,      # [ECG_z] (add R_marker by setting 2)
                 d_token: int = 128,
                 max_beats: int = 12,
                 trf_layers: int = 2,
                 trf_heads: int = 8,
                 p_drop_enc: float = 0.10,
                 p_drop_trf: float = 0.35):
        super().__init__()
        self.fs = fs

        # Encoders
        self.enc_ecg = ModalityEncoder(in_ch_ecg, p_drop=p_drop_enc)
        self.enc_ppg = ModalityEncoder(in_ch_ppg, p_drop=p_drop_enc)

        # Landmark scorers
        self.land = LandmarkHeads()

        # Tokenizer
        self.tokenizer = BeatTokenizer(
            fs=fs, d_token=d_token, max_beats=max_beats,
            foot_band_s=0.30, crop_rad_s=0.12, tau=0.15,
            conf_thresh=0.40, p_drop=0.10
        )

        # Transformer over beats
        self.trf = BeatTransformer(
            d_in=d_token + 3,  # + [PAT,1/PAT,HR]
            d_model=128, n_layers=trf_layers, n_heads=trf_heads, p_drop=p_drop_trf
        )

        # Heads
        self.heads = Heads(d_model=128, p_drop=0.30)

    def forward(self, x, demo=None):
        """
        x: [B, C, T] with C = in_ch_ecg + in_ch_ppg, ordered as:
           x[:, :in_ch_ppg]  -> PPG channels
           x[:, in_ch_ppg:]  -> ECG channels
        demo: [B,2] (age, sex) or None
        Returns:
          sbp, dbp, aux dict (for training/interpretability)
        """
        B, C, T = x.shape
        # split modalities
        # convention: first PPG block, then ECG block
        # update here if your channel order differs
        ppg = x[:, :self.enc_ppg.net[0].conv.in_channels, :]
        ecg = x[:, self.enc_ppg.net[0].conv.in_channels:, :]

        # encoders (T -> T/2)
        Fe = self.enc_ecg(ecg)  # [B,128,T/2]
        Fp = self.enc_ppg(ppg)  # [B,128,T/2]

        # landmark logits
        r_logit, f_logit = self.land(Fe, Fp)  # [B,T/2] each

        # tokens + PAT + mask
        tokens, pat, mask, r_idx = self.tokenizer(Fe, Fp, r_logit, f_logit)  # [B,K,d+3], [B,K], [B,K]

        # transformer
        pooled, per_tok = self.trf(tokens, mask)  # [B,128], [B,K,128]

        # heads
        sbp, dbp, beat_bp = self.heads(pooled, per_tok, demo)

        aux = {
            "r_logit": r_logit,     # [B,T/2]
            "f_logit": f_logit,     # [B,T/2]
            "pat": pat,             # [B,K] seconds
            "mask": mask,           # [B,K] 0/1
            "r_idx": r_idx,         # [B,K] int
            "beat_bp": beat_bp,     # [B,K,2] (SBP, DBP) for physics/aux losses
        }
        return sbp, dbp, aux
    
