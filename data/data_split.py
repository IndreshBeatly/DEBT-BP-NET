import os
import glob
import json
import numpy as np

from sklearn.model_selection import StratifiedShuffleSplit

# --------------------------- CONFIG ---------------------------------
DATA_ROOT = "/home/beatly-digital/Documents/indresh/FULL_DATA_MIMIC/"  # folder containing subject
NPZ_GLOB  = "win*.npz"                           # pattern of window files inside each subject folder
USE_INCLUDE_FLAG = True                          # if present, ignore windows with IncludeFlag == 0
LABEL_SBP_KEY = "SegSBP"
LABEL_DBP_KEY = "SegDBP"
# Subject-level statistic to stratify on: "mean" | "median"
AGG = "mean"
# Number of quantile bins per axis (SBP and DBP). 4 or 5 is typical.
N_BINS_SBP = 5
N_BINS_DBP = 5

# Split ratios
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15
RANDOM_STATE = 42

# Output files
TRAIN_TXT = "train.txt"
VAL_TXT   = "val.txt"
TEST_TXT  = "test.txt"
STATS_JSON = "subject_bp_stats.json"  # (optional) to inspect per-subject SBP/DBP
# --------------------------------------------------------------------


def aggregate(values, how="mean"):
    if how == "mean":
        return float(np.mean(values))
    elif how == "median":
        return float(np.median(values))
    else:
        raise ValueError("AGG must be 'mean' or 'median'")

def collect_subject_stats():
    """
    Walk DATA_ROOT, compute per-subject SBP/DBP aggregate.
    Returns:
        subj_ids: list[str]
        sbp_stats: np.ndarray shape (N,)
        dbp_stats: np.ndarray shape (N,)
    """
    subj_ids, sbp_stats, dbp_stats = [], [], []

    subjects = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])
    if not subjects:
        raise RuntimeError(f"No subject folders found under {DATA_ROOT}")

    for sid in subjects:
        folder = os.path.join(DATA_ROOT, sid)
        npz_files = sorted(glob.glob(os.path.join(folder, NPZ_GLOB)))
        if not npz_files:
            # skip empty subject
            continue
        print(f"Processing {sid}")
        sbp_vals, dbp_vals = [], []
        for fp in npz_files:
            try:
                d = np.load(fp)
            except Exception:
                continue

            if USE_INCLUDE_FLAG and ("IncludeFlag" in d) and (int(d["IncludeFlag"]) == 0):
                continue

            if LABEL_SBP_KEY not in d or LABEL_DBP_KEY not in d:
                continue

            sbp = d[LABEL_SBP_KEY]
            dbp = d[LABEL_DBP_KEY]

            # Handle scalar vs array labels
            if np.ndim(sbp) == 0:
                sbp_vals.append(float(sbp))
            else:
                sbp_vals.extend([float(x) for x in np.array(sbp).ravel().tolist()])

            if np.ndim(dbp) == 0:
                dbp_vals.append(float(dbp))
            else:
                dbp_vals.extend([float(x) for x in np.array(dbp).ravel().tolist()])

        if len(sbp_vals) == 0 or len(dbp_vals) == 0:
            # skip subjects with no valid labels
            continue

        subj_ids.append(sid)
        sbp_stats.append(aggregate(np.array(sbp_vals), AGG))
        dbp_stats.append(aggregate(np.array(dbp_vals), AGG))

    if len(subj_ids) == 0:
        raise RuntimeError("No subjects with valid SBP/DBP labels found.")

    return subj_ids, np.array(sbp_stats), np.array(dbp_stats)

def make_strata_labels(sbp_stats, dbp_stats, n_bins_sbp, n_bins_dbp):
    """
    Turn continuous SBP/DBP subject stats into discrete strata via quantile binning.
    Returns a list of string labels like 's2-d3' (sbp bin 2, dbp bin 3).
    """
    # Compute quantile edges, ensuring unique edges
    def quantile_bins(x, n_bins):
        qs = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(x, qs))
        # If duplicates collapse bins, fall back to np.histogram_bin_edges
        if len(edges) < n_bins + 1:
            edges = np.histogram_bin_edges(x, bins=n_bins)
        return edges

    sbp_edges = quantile_bins(sbp_stats, n_bins_sbp)
    dbp_edges = quantile_bins(dbp_stats, n_bins_dbp)

    # Digitize into bins [1..n_bins] then shift to [0..n_bins-1]
    sbp_bins = np.clip(np.digitize(sbp_stats, sbp_edges[1:-1], right=True), 0, n_bins_sbp-1)
    dbp_bins = np.clip(np.digitize(dbp_stats, dbp_edges[1:-1], right=True), 0, n_bins_dbp-1)

    strata = [f"s{sb}-{ 'd'+str(db) }" for sb, db in zip(sbp_bins, dbp_bins)]
    return strata, sbp_edges.tolist(), dbp_edges.tolist()

def stratified_three_way_split(ids, strata):
    """
    3-way split using two StratifiedShuffleSplits:
      1) TempTrainVal vs Test
      2) Train vs Val (on TempTrainVal)
    """
    ids = np.array(ids)
    strata = np.array(strata)

    # 1) hold out TEST
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=TEST_RATIO, random_state=RANDOM_STATE)
    trainval_idx, test_idx = next(sss1.split(ids, strata))

    ids_trainval, strata_trainval = ids[trainval_idx], strata[trainval_idx]
    ids_test = ids[test_idx]

    # 2) split TRAIN vs VAL inside trainval
    # Desired train proportion out of trainval:
    train_prop_in_trainval = TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=1 - train_prop_in_trainval,
                                  random_state=RANDOM_STATE)
    train_idx, val_idx = next(sss2.split(ids_trainval, strata_trainval))
    ids_train = ids_trainval[train_idx]
    ids_val   = ids_trainval[val_idx]

    return ids_train.tolist(), ids_val.tolist(), ids_test.tolist()

def save_txt(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def main():
    subj_ids, sbp_stats, dbp_stats = collect_subject_stats()
    print(f"Found {len(subj_ids)} subjects with labels.")

    strata, sbp_edges, dbp_edges = make_strata_labels(sbp_stats, dbp_stats, N_BINS_SBP, N_BINS_DBP)

    # For debugging/traceability: save per-subject stats
    stats = {
        "subjects": subj_ids,
        "sbp_stats": sbp_stats.tolist(),
        "dbp_stats": dbp_stats.tolist(),
        "sbp_bin_edges": sbp_edges,
        "dbp_bin_edges": dbp_edges,
        "agg": AGG,
        "n_bins_sbp": N_BINS_SBP,
        "n_bins_dbp": N_BINS_DBP
    }
    with open(STATS_JSON, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    train_ids, val_ids, test_ids = stratified_three_way_split(subj_ids, strata)

    print(f"Train: {len(train_ids)} | Val: {len(val_ids)} | Test: {len(test_ids)} | Total: {len(subj_ids)}")
    save_txt(TRAIN_TXT, train_ids)
    save_txt(VAL_TXT, val_ids)
    save_txt(TEST_TXT, test_ids)
    print(f"Wrote:\n  {TRAIN_TXT}\n  {VAL_TXT}\n  {TEST_TXT}")
    print(f"Saved subject stats to {STATS_JSON}")

if __name__ == "__main__":
    main()
