"""Leakage-aware stratified group splitting + automatic leakage verification."""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .dedup import UnionFind, popcount64


def subject_ids(df: pd.DataFrame, regex):
    if not regex:
        return None
    rx = re.compile(regex)
    out = []
    for p in df["rel_path"]:
        m = rx.search(p.replace("\\", "/").split("/")[-1])
        out.append(m.group("sid") if m and "sid" in m.groupdict() else None)
    return out


def make_splits(train_df: pd.DataFrame, cfg: dict, seed: int) -> pd.DataFrame:
    """Stratified GROUP k-fold: duplicate/near-duplicate/embedding-proximity groups (and subjects, if identifiers
    exist) never straddle splits. NOTE: stratification alone does not remove domain leakage (see report)."""
    df = train_df.reset_index(drop=True).copy()
    groups = df["leak_group"].values.copy()
    sids = subject_ids(df, cfg["dedup"].get("subject_id_regex"))
    df["subject_id"] = sids if sids is not None else None
    if sids is not None:
        uf = UnionFind(len(df))
        first = {}
        for i, s in enumerate(sids):
            if s is None:
                continue
            key = (df.at[i, "dataset"], s)
            if key in first:
                uf.union(first[key], i)
            else:
                first[key] = i
        sg = uf.labels()
        # combine subject components with existing groups
        uf2 = UnionFind(len(df))
        gfirst = {}
        for i in range(len(df)):
            for key in (("g", groups[i]), ("s", sg[i])):
                if key in gfirst:
                    uf2.union(gfirst[key], i)
                else:
                    gfirst[key] = i
        groups = uf2.labels()
    df["split_group"] = groups
    n_folds = cfg["split"]["n_folds"]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, te) in enumerate(sgkf.split(df, df["label"], groups)):
        fold[te] = k
    df["fold"] = fold
    df["split"] = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
    return df


def verify_splits(df: pd.DataFrame, hashes_phash, uid_to_pos, class_names, cfg, checks):
    """Hard checks: group/hash disjointness, class presence, near-duplicate distance across splits."""
    res = {}
    # 1 split-group disjointness
    gs = df.groupby("split_group")["split"].nunique()
    res["groups_spanning_splits"] = int((gs > 1).sum())
    checks.add("split: no duplicate/leak group spans two splits", res["groups_spanning_splits"] == 0,
               f"{res['groups_spanning_splits']} groups span splits")
    # 2 exact-hash disjointness
    sh = df.groupby("sha256")["split"].nunique()
    res["sha_spanning_splits"] = int((sh > 1).sum())
    checks.add("split: no exact (SHA-256) duplicate across splits", res["sha_spanning_splits"] == 0,
               f"{res['sha_spanning_splits']} hashes span splits")
    # 3 class presence
    mn = cfg["split"]["min_per_class_per_split"]
    ct = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    res["counts"] = {s: {class_names[k]: int(ct.loc[s, k]) if k in ct.columns else 0 for k in range(len(class_names))}
                     for s in ["train", "val", "test"] if s in ct.index}
    ok = all(v >= mn for s in res["counts"].values() for v in s.values()) and set(res["counts"]) == {"train", "val", "test"}
    checks.add("split: every class has >= min samples in train/val/test", ok, str(res["counts"]))
    # 4 perceptual cross-split distance (test/val vs train), dihedral aware
    pos = np.array([uid_to_pos[u] for u in df["uid"]])
    ph = hashes_phash[pos]
    tr = ph[(df["split"] == "train").values]
    thr = cfg["dedup"]["phash_threshold"]
    close = 0
    for name in ["val", "test"]:
        q = ph[(df["split"] == name).values][:, 0]
        for a in range(0, len(q), 256):
            d = popcount64(q[a:a + 256, None, None] ^ tr[None, :, :]).min(axis=(1, 2))
            close += int((d <= thr).sum())
    res["near_duplicate_val_test_vs_train"] = close
    # near-duplicates share a group by construction; a non-zero count here only arises from distance matches that
    # failed the thumbnail-correlation confirmation, so it is reported as a warning and not as a failure.
    checks.add("split: unconfirmed pHash near matches between train and val/test (informational)", close == 0,
               f"{close} val/test images within pHash<= {thr} of a train image but not confirmed as duplicates",
               critical=False)
    return res
