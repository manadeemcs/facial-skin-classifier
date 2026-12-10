"""Clear Skin verification. Definition: facial skin WITHOUT clearly visible instances of the five target conditions.
The skin-type label 'normal' is only a *candidate* pool; every candidate goes through a documented QC process:
  1. file quality + skin-fraction filters
  2. screening with a 5-condition model trained on the condition dataset (flags candidates that look like a condition)
  3. optional manual overrides (CSV) after visual review of the generated contact sheets
Accepted / rejected images and reasons are recorded in the master manifest and in clear_skin_qc_report.json."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .utils import log


def contact_sheet(images, positions, out_png, title, cols=8, thumb=96):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    positions = list(positions)
    if not positions:
        return None
    rows = int(np.ceil(len(positions) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.6 + 0.5))
    axes = np.atleast_1d(axes).ravel()
    for ax, p in zip(axes, positions):
        ax.imshow(images[p])
        ax.set_title(str(p), fontsize=5)
        ax.axis("off")
    for ax in axes[len(positions):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return str(out_png)


def screen_candidates(images, cond_rows, cand_rows, cfg, seed, size, batch_size):
    """cond_rows: DataFrame(cache_idx, y 0..4, group); cand_rows: DataFrame(cache_idx).
    Returns dict(probs[n,5] | None, val_acc, trained)."""
    from . import models as M
    from .data import make_dataset
    cs = cfg["clear_skin"]
    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    tr, va = next(sgkf.split(cond_rows, cond_rows["y"], cond_rows["group"]))
    ctr, cva = cond_rows.iloc[tr], cond_rows.iloc[va]
    model = M.build_transfer("mobilenetv2", 5, size, cfg["train"]["pretrained"])
    M.set_trainable(model, "head")
    M.compile_model(model, 1e-3)
    dtr = make_dataset(images, ctr["cache_idx"].values, ctr["y"].values, batch_size, True, seed)
    dva = make_dataset(images, cva["cache_idx"].values, cva["y"].values, batch_size, False)
    model.fit(dtr, validation_data=dva, epochs=cs["screen_epochs"], verbose=2)
    val_acc = float(model.evaluate(dva, verbose=0)[1])
    dca = make_dataset(images, cand_rows["cache_idx"].values, np.zeros(len(cand_rows), dtype=int), batch_size, False)
    from scipy.special import softmax
    logits = np.concatenate([model.predict_on_batch(x) for x, _ in dca]).astype("float32")
    return {"probs": softmax(logits, axis=1), "val_acc": val_acc, "trained": True}


def decide_clear(master: pd.DataFrame, cand_index, ok_index, probs, val_acc, cfg) -> tuple:
    """Sets clear_status / clear_reason for every Clear-Skin candidate row.
    cand_index: all candidate rows; ok_index: candidates that passed the file/skin filters (and were screened);
    probs: 5-condition probabilities for ok_index rows (or None). Returns (master, report dict)."""
    cs = cfg["clear_skin"]
    m = master.copy()
    for col, default in [("clear_status", ""), ("clear_reason", ""), ("screen_max_prob", np.nan), ("screen_pred", "")]:
        m[col] = default
    ok_set = set(ok_index)
    bad = [i for i in cand_index if i not in ok_set]
    for i in bad:
        m.at[i, "clear_status"], m.at[i, "clear_reason"] = "rejected", m.at[i, "clear_filter_reasons"]
    rep = {"n_candidates": int(len(cand_index)), "n_rejected_by_filters": int(len(bad)), "screen_used": False,
           "screen_val_acc_5class": val_acc, "screen_note": ""}
    flagged = []
    if probs is not None and len(ok_index):
        pm, pc = probs.max(1), probs.argmax(1)
        m.loc[list(ok_index), "screen_max_prob"] = pm
        m.loc[list(ok_index), "screen_pred"] = [str(x) for x in pc]
        flagged = [i for i, v in zip(ok_index, pm) if v >= cs["screen_reject_prob"]]
        frac = len(flagged) / len(ok_index)
        rep["screen_flagged"], rep["screen_flagged_fraction"] = len(flagged), frac
        if val_acc is not None and val_acc >= 0.5 and frac <= cs["screen_max_reject_fraction"]:
            rep["screen_used"] = True
            for i in flagged:
                m.at[i, "clear_status"], m.at[i, "clear_reason"] = "rejected", "screen_model_sees_condition"
        else:
            rep["screen_note"] = ("screening model judged UNRELIABLE (low validation accuracy or too many flags -> "
                                  "likely domain shift): flags recorded but NOT used to reject. Manual review of the "
                                  "contact sheets is strongly recommended.")
    for i in ok_index:
        if m.at[i, "clear_status"] == "":
            m.at[i, "clear_status"] = "accepted"
    return m, rep


def apply_manual_overrides(master: pd.DataFrame, csv_path) -> tuple:
    """CSV columns: uid, decision (accept|reject), note. Applied to Clear-Skin candidates only."""
    from pathlib import Path
    m = master.copy()
    if not Path(csv_path).exists():
        return m, 0
    ov = pd.read_csv(csv_path)
    n = 0
    for _, r in ov.iterrows():
        idx = m.index[m["uid"] == r["uid"]]
        if len(idx) == 0 or m.at[idx[0], "map_status"] != "clear_candidate":
            continue
        d = str(r["decision"]).lower()
        if d.startswith("rej"):
            m.at[idx[0], "clear_status"], m.at[idx[0], "clear_reason"] = "rejected", f"manual:{r.get('note', '')}"
            n += 1
        elif d.startswith("acc"):
            m.at[idx[0], "clear_status"], m.at[idx[0], "clear_reason"] = "accepted", f"manual:{r.get('note', '')}"
            n += 1
    log(f"manual Clear-Skin overrides applied: {n}")
    return m, n
