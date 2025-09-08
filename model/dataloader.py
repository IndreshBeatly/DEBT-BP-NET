# dataloader.py
import os, glob, random
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import WeightedRandomSampler
from scipy.signal import savgol_filter, welch


# ----------------------------- I/O helpers -----------------------------

def read_id_list(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def list_npz_for_subjects(
    data_root: str,
    subject_ids: List[str],
    pattern: str = "*.npz",
    max_windows_per_subject: Optional[int] = None,
    seed: int = 42
) -> List[str]:
    rng = random.Random(seed)
    paths = []
    for sid in subject_ids:
        subj_dir = os.path.join(data_root, sid)
        files = sorted(glob.glob(os.path.join(subj_dir, pattern)))
        if max_windows_per_subject is not None and len(files) > max_windows_per_subject:
            files = rng.sample(files, max_windows_per_subject)
        paths.extend(files)
    return paths


# ----------------------- light feature functions -----------------------

def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-6
    return (x - med) / mad


def unit_minmax(x: np.ndarray) -> np.ndarray:
    rng = np.ptp(x) + 1e-6
    return (x - np.min(x)) / rng


def compute_derivatives_sg(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Light Savitzky–Golay derivatives; window is fs-aware (~0.12 s).
    Assumes x already cleaned in NPZ.
    """
    win = max(5, int(round(0.12 * fs)) | 1)  # odd window, ~120 ms
    vpg = savgol_filter(x, win_length=win, polyorder=2, deriv=1, delta=1.0/fs, mode="interp")
    apg = savgol_filter(x, win_length=win, polyorder=2, deriv=2, delta=1.0/fs, mode="interp")
    return vpg.astype(np.float32), apg.astype(np.float32)


def snr_ppg_welch(x: np.ndarray, fs: float, lo: float = 0.5, hi: float = 8.0) -> float:
    f, pxx = welch(x, fs=fs, nperseg=min(1024, len(x)))
    band = (f >= lo) & (f <= hi)
    num = float(np.sum(pxx[band]))
    den = float(np.sum(pxx)) + 1e-8
    return num / den


# -------------------------- label norm stats ---------------------------

def compute_label_norm_stats(train_paths: List[str]) -> Dict[str, Tuple[float, float]]:
    sbps, dbps = [], []
    for p in train_paths:
        d = np.load(p)
        sbps.append(float(np.array(d["SegSBP"]).reshape(-1)[0]))
        dbps.append(float(np.array(d["SegDBP"]).reshape(-1)[0]))
    sbps = np.asarray(sbps, dtype=np.float32)
    dbps = np.asarray(dbps, dtype=np.float32)
    return {
        "sbp": (float(sbps.mean()), float(sbps.std(ddof=0) + 1e-6)),
        "dbp": (float(dbps.mean()), float(dbps.std(ddof=0) + 1e-6)),
    }


# -------------------------------- Dataset ------------------------------

class ECGPPGDataset(Dataset):
    """
    Builds channels for the model:
      X = [PPG_minmax, PPG_robustZ, VPG_robustZ, APG_robustZ, ECG_robustZ]  -> [5, T]
      y = [z(SBP), z(DBP)]
      demo = [Age, Gender]
    Notes:
      - All heavy preprocessing assumed done before saving NPZ.
      - Derivatives are light SG numeric derivatives (can be disabled).
    """
    def __init__(
        self,
        file_paths: List[str],
        y_norm_stats: Dict[str, Tuple[float, float]],
        fs: float = 125.0,
        add_derivatives: bool = True,
        snr_threshold: Optional[float] = None,   # if set, low-SNR samples are re-picked
        resample_on_low_snr: bool = True,        # keep trying new index until SNR OK
        seed: int = 42
    ):
        self.file_paths = file_paths
        self.fs = fs
        self.add_derivatives = add_derivatives
        self.snr_threshold = snr_threshold
        self.resample_on_low_snr = resample_on_low_snr
        self.y_norm = y_norm_stats
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.file_paths)

    def _z(self, value: float, key: str) -> float:
        mu, sd = self.y_norm[key]
        sd = sd if sd > 1e-6 else 1.0
        return (value - mu) / sd

    def _load_npz(self, idx: int):
        path = self.file_paths[idx]
        d = np.load(path)

        # Required keys per your spec
        ppg = np.asarray(d["ppg"], dtype=np.float32)
        ecg = np.asarray(d["ECG_Record_F"], dtype=np.float32)

        sbp = float(np.array(d["SegSBP"]).reshape(-1)[0])
        dbp = float(np.array(d["SegDBP"]).reshape(-1)[0])

        age = float(np.array(d["Age"]).reshape(-1)[0])
        gender = float(np.array(d["Gender"]).reshape(-1)[0]) % 2  # 0/1

        return ppg, ecg, sbp, dbp, age, gender

    def __getitem__(self, idx: int):
        # Optional: re-draw until SNR passes (only if threshold set)
        attempt = 0
        while True:
            ppg, ecg, sbp, dbp, age, gender = self._load_npz(idx)

            if self.snr_threshold is None:
                break

            snr = snr_ppg_welch(ppg, self.fs)
            if snr >= self.snr_threshold or not self.resample_on_low_snr:
                break

            # try a new random index from same dataset range
            idx = int(self.rng.integers(low=0, high=len(self.file_paths)))
            attempt += 1
            if attempt > 6:  # give up after a few tries
                break

        # Build channels
        ppg_minmax = unit_minmax(ppg)
        ppg_z = robust_z(ppg)

        if self.add_derivatives:
            vpg, apg = compute_derivatives_sg(ppg, self.fs)
            vpg_z = robust_z(vpg)
            apg_z = robust_z(apg)
        else:
            vpg_z = np.zeros_like(ppg_z, dtype=np.float32)
            apg_z = np.zeros_like(ppg_z, dtype=np.float32)

        ecg_z = robust_z(ecg)

        X = np.stack([ppg_minmax, ppg_z, vpg_z, apg_z, ecg_z], axis=0).astype(np.float32)  # [5,T]
        X = torch.from_numpy(X)

        y = torch.tensor([self._z(sbp, "sbp"), self._z(dbp, "dbp")], dtype=torch.float32)
        demo = torch.tensor([age, gender], dtype=torch.float32)

        return X, (y, demo)


# ----------------------------- Builders --------------------------------

def build_loaders(
    data_root: str,
    train_ids_txt: str,
    val_ids_txt: str,
    test_ids_txt: str,
    fs: float = 125.0,
    batch_size: int = 64,
    num_workers: int = 4,
    pin_memory: bool = True,
    add_derivatives: bool = True,
    snr_threshold: Optional[float] = None,
    resample_on_low_snr: bool = True,
    balanced_sampler: bool = False,
    extreme_boost: float = 0.75,           # upweight extremes (z-score)
    max_windows_per_subject: Optional[int] = None,
    seed: int = 42
):
    """
    Returns:
      train_loader, val_loader, test_loader, y_norm_stats
    """
    train_ids = read_id_list(train_ids_txt)
    val_ids   = read_id_list(val_ids_txt)
    test_ids  = read_id_list(test_ids_txt)

    train_paths = list_npz_for_subjects(
        data_root, train_ids, pattern="*.npz",
        max_windows_per_subject=max_windows_per_subject, seed=seed
    )
    val_paths = list_npz_for_subjects(data_root, val_ids, pattern="*.npz", seed=seed)
    test_paths = list_npz_for_subjects(data_root, test_ids, pattern="*.npz", seed=seed)

    if len(train_paths) == 0:
        raise RuntimeError("No training NPZ files found. Check paths and splits.")

    # Label normalization from TRAIN ONLY
    y_norm_stats = compute_label_norm_stats(train_paths)
    print("Label normalization (train-only):", y_norm_stats)

    # Datasets
    dtrain = ECGPPGDataset(
        train_paths, y_norm_stats, fs=fs,
        add_derivatives=add_derivatives,
        snr_threshold=snr_threshold,
        resample_on_low_snr=resample_on_low_snr,
        seed=seed
    )
    dval = ECGPPGDataset(
        val_paths, y_norm_stats, fs=fs,
        add_derivatives=add_derivatives,
        snr_threshold=None,  # don't resample during val
        resample_on_low_snr=False,
        seed=seed
    )
    dtest = ECGPPGDataset(
        test_paths, y_norm_stats, fs=fs,
        add_derivatives=add_derivatives,
        snr_threshold=None,
        resample_on_low_snr=False,
        seed=seed
    )

    # Samplers / loaders
    if balanced_sampler:
        # Weight by extremeness of SBP/DBP on TRAIN
        # w_i = 1 + extreme_boost * mean(|z_sbp|, |z_dbp|)
        sbp_mu, sbp_sd = y_norm_stats["sbp"]
        dbp_mu, dbp_sd = y_norm_stats["dbp"]

        weights = []
        for p in train_paths:
            d = np.load(p)
            sbp = float(np.array(d["SegSBP"]).reshape(-1)[0])
            dbp = float(np.array(d["SegDBP"]).reshape(-1)[0])
            z_s = abs((sbp - sbp_mu) / (sbp_sd if sbp_sd > 1e-6 else 1.0))
            z_d = abs((dbp - dbp_mu) / (dbp_sd if dbp_sd > 1e-6 else 1.0))
            w = 1.0 + extreme_boost * float(0.5 * (z_s + z_d))
            weights.append(w)
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(
            dtrain, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=pin_memory
        )
    else:
        train_loader = DataLoader(
            dtrain, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory
        )

    val_loader = DataLoader(
        dval, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        dtest, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader, y_norm_stats
