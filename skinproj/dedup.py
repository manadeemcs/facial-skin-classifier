"""Exact + perceptual duplicate detection across all datasets; duplicate groups; external-overlap detection."""
import numpy as np
import pandas as pd

from .utils import log

_M1, _M2, _M4, _H01 = (np.uint64(0x5555555555555555), np.uint64(0x3333333333333333),
                       np.uint64(0x0F0F0F0F0F0F0F0F), np.uint64(0x0101010101010101))


def popcount64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    x = x - ((x >> np.uint64(1)) & _M1)
    x = (x & _M2) + ((x >> np.uint64(2)) & _M2)
    x = (x + (x >> np.uint64(4))) & _M4
    return ((x * _H01) >> np.uint64(56)).astype(np.int32)


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)

    def labels(self):
        return np.array([self.find(i) for i in range(len(self.p))])


def near_duplicate_pairs(ph: np.ndarray, thumb: np.ndarray, valid: np.ndarray, thr: int, corr_min: float,
                         dihedral_invariant=True, chunk=48):
    """Candidate by pHash Hamming distance (min over 8 flips/rotations of the second image), confirm with
    thumbnail correlation. Returns list of (i, j, dist) with i<j (positions in the arrays) and the full
    nearest-neighbour distance array (for diagnostics)."""
    from .quality import dihedral
    n = len(ph)
    base = ph[:, 0]
    variants = ph if dihedral_invariant else ph[:, :1]
    pairs = []
    nn = np.full(n, 64, dtype=np.int32)
    idx_valid = np.where(valid)[0]
    for a in range(0, len(idx_valid), chunk):
        ii = idx_valid[a:a + chunk]
        d = popcount64(base[ii][:, None, None] ^ variants[None, idx_valid, :]).min(axis=2)  # (c, nv)
        for r, i in enumerate(ii):
            row = d[r].copy()
            row[idx_valid == i] = 64
            nn[i] = min(nn[i], row.min())
            for jj in np.where(row <= thr)[0]:
                j = idx_valid[jj]
                if j <= i:
                    continue
                # confirm: best dihedral variant of j against i
                best = -1.0
                a_ = thumb[i].ravel() - thumb[i].mean()
                for k in range(8 if dihedral_invariant else 1):
                    b_ = dihedral(thumb[j], k).ravel()
                    b_ = b_ - b_.mean()
                    den = np.linalg.norm(a_) * np.linalg.norm(b_)
                    c = float(a_ @ b_ / den) if den > 1e-6 else (1.0 if np.allclose(a_, b_, atol=2) else 0.0)
                    best = max(best, c)
                if best >= corr_min:
                    pairs.append((int(i), int(j), int(row[jj])))
    return pairs, nn


def run_dedup(master: pd.DataFrame, hashes: dict, cfg: dict) -> pd.DataFrame:
    """Adds: exact_group, dup_group (exact+near merged), dedup_status, dedup_reason.
    Policy
      * exact duplicates (same SHA-256): keep one copy (training datasets before external); different labels -> all removed
      * near duplicates: kept but share `dup_group` so splits keep them together; conflicting labels -> group removed
      * external images that duplicate/near-duplicate any training-source image are excluded from external testing."""
    df = master.copy()
    n = len(df)
    pos = {u: k for k, u in enumerate(df["uid"])}
    valid = df["ok"].fillna(False).values.astype(bool)
    df["dedup_status"] = "keep"
    df["dedup_reason"] = ""
    uf = UnionFind(n)

    # ---- exact duplicates
    prio = {"conditions": 0, "skintype": 1, "external": 2}
    for sha, g in df[valid].groupby("sha256"):
        if len(g) < 2:
            continue
        idx = [pos[u] for u in g["uid"]]
        for j in idx[1:]:
            uf.union(idx[0], j)
        labs = {c for c in g["mapped_class"] if c} | {c for c in g["map_status"] if c == "clear_candidate"}
        if len(labs) > 1:
            df.loc[g.index, ["dedup_status", "dedup_reason"]] = ["removed", "exact_duplicate_label_conflict"]
            continue
        g2 = g.assign(_p=g["dataset"].map(prio)).sort_values(["_p", "uid"])
        keep_uid = g2.iloc[0]["uid"]
        for _, r in g2.iloc[1:].iterrows():
            if df.at[r.name, "dedup_status"] == "keep":
                why = f"exact_duplicate_of_uid_{keep_uid}"
                if r["dataset"] == "external" and g2.iloc[0]["dataset"] != "external":
                    why = f"external_overlap_exact_with_uid_{keep_uid}"
                df.at[r.name, "dedup_status"], df.at[r.name, "dedup_reason"] = "removed", why
    df["exact_dup_count"] = df.groupby("sha256")["uid"].transform("count").where(valid, 1)

    # ---- near duplicates
    ph, th = hashes["phash"], hashes["thumb"]
    d = cfg["dedup"]
    pairs, nn = near_duplicate_pairs(ph, th, valid, d["phash_threshold"], d["thumb_corr_min"], d["dihedral_invariant"])
    for i, j, _ in pairs:
        uf.union(i, j)
    df["nn_phash_dist"] = nn
    log(f"near-duplicate pairs (confirmed): {len(pairs)}")
    df["dup_group"] = uf.labels()
    df = _finalise_groups(df)
    df["leak_group"] = df["dup_group"]
    return df


def _finalise_groups(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sizes = df.groupby("dup_group")["uid"].transform("count")
    df["dup_group_size"] = sizes
    kept = df[df["dedup_status"] == "keep"]
    # label conflicts among training-source images inside one near-duplicate group
    lab = kept.assign(_l=np.where(kept["dataset"] == "skintype", "Clear_Skin", kept["mapped_class"]))
    lab = lab[(lab["dataset"] != "external") & (lab["_l"] != "")]
    conflict = lab.groupby("dup_group")["_l"].nunique()
    bad = set(conflict[conflict > 1].index)
    m = df["dup_group"].isin(bad) & (df["dataset"] != "external") & (df["dedup_status"] == "keep")
    df.loc[m, ["dedup_status", "dedup_reason"]] = ["removed", "near_duplicate_label_conflict"]
    # external images sharing a group with any training-source image
    train_groups = set(df.loc[df["dataset"].isin(["conditions", "skintype"]) & df["ok"].fillna(False), "dup_group"])
    m = (df["dataset"] == "external") & df["dup_group"].isin(train_groups) & (df["dedup_status"] == "keep")
    df.loc[m, ["dedup_status", "dedup_reason"]] = ["removed", "external_overlap_near_duplicate_with_training_source"]
    return df


def merge_extra_groups(df: pd.DataFrame, extra_pairs) -> pd.DataFrame:
    """Embedding-proximity links (proxy for same subject / same session). They only widen `leak_group` (used for
    splitting) and exclude external images that sit next to a training-source image; they never delete training
    images (two different conditions of one person are legitimate samples)."""
    df = df.copy()
    gids = df["dup_group"].unique()
    gpos = {g: k for k, g in enumerate(gids)}
    uf = UnionFind(len(gids))
    pos_group = df["dup_group"].map(gpos).values
    for i, j in extra_pairs:
        uf.union(pos_group[i], pos_group[j])
    root = uf.labels()
    df["leak_group"] = root[pos_group]
    train_groups = set(df.loc[df["dataset"].isin(["conditions", "skintype"]) & df["ok"].fillna(False), "leak_group"])
    m = (df["dataset"] == "external") & df["leak_group"].isin(train_groups) & (df["dedup_status"] == "keep")
    df.loc[m, ["dedup_status", "dedup_reason"]] = ["removed", "external_overlap_embedding_proximity"]
    return df


def duplicate_report(df: pd.DataFrame) -> dict:
    g = df[df["ok"].fillna(False)]
    grp = g.groupby("dup_group")
    multi = grp.filter(lambda x: len(x) > 1)
    cross = grp.filter(lambda x: x["dataset"].nunique() > 1)
    return {
        "n_images": int(len(g)),
        "n_exact_duplicate_images_removed": int(df["dedup_reason"].str.startswith("exact_duplicate_of").sum()),
        "n_external_overlap_excluded": int(df["dedup_reason"].str.startswith("external_overlap").sum()),
        "n_label_conflict_removed": int(df["dedup_reason"].str.contains("label_conflict").sum()),
        "n_groups_with_multiple_images": int(multi["dup_group"].nunique()),
        "n_images_in_multi_groups": int(len(multi)),
        "n_cross_dataset_groups": int(cross["dup_group"].nunique()),
        "largest_group_size": int(g["dup_group"].value_counts().max()) if len(g) else 0,
        "removed_by_reason": df.loc[df["dedup_status"] == "removed", "dedup_reason"]
            .str.replace(r"_uid_\d+", "", regex=True).value_counts().to_dict(),
        "per_dataset_multi_group_images": multi["dataset"].value_counts().to_dict(),
    }
