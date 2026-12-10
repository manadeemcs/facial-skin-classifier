"""Independent external evaluation (Dataset 2). Rules enforced here:
  * only classes that were explicitly signed off after visual inspection are scored (see signoff file)
  * pigmentation is never assumed to be Dark_Spots; unmapped classes get NO accuracy
  * all six output probabilities are retained; a prediction outside the verified target class counts as WRONG
  * no Clear_Skin external metrics are produced (the external set has no verified Clear Skin annotation)
  * results are never used for model selection or fine-tuning."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn import metrics as skm

from .utils import load_json, normalize_label


def load_signoff(path, cfg) -> dict:
    """Returns {normalised_external_label: target_class} for valid sign-offs only."""
    raw = load_json(path, {}) or {}
    cmap = {normalize_label(k): (v or {}).get("target") for k, v in cfg["external_mapping"].items()}
    out = {}
    for k, v in raw.items():
        nk = normalize_label(k)
        tgt = v.get("target") if isinstance(v, dict) else None
        if nk in cmap and cmap[nk] and tgt == cmap[nk] and tgt != cfg["clear_class"] and tgt in cfg["classes"]:
            out[nk] = tgt
    return out


def review_grids(images, ext_rows: pd.DataFrame, out_dir, per_label=40, seed=0):
    """One contact sheet per external label so the mapping can be inspected before sign-off."""
    from pathlib import Path
    from .clear_skin import contact_sheet
    out = {}
    rng = np.random.default_rng(seed)
    for lab, g in ext_rows.groupby("labelset"):
        pos = list(rng.choice(g["cache_idx"].values, size=min(per_label, len(g)), replace=False))
        out[lab] = contact_sheet(images, pos, Path(out_dir) / f"external_label_{normalize_label(lab) or 'none'}.png",
                                 f"external label '{lab}' (n={len(g)}) - does it show the claimed condition?", cols=8)
    return out


def predict_external(model, images, ext_rows, class_names, temperature, batch_size):
    from .data import make_dataset
    ds = make_dataset(images, ext_rows["cache_idx"].values, np.zeros(len(ext_rows), dtype=int), batch_size, False)
    logits = np.concatenate([model.predict_on_batch(x) for x, _ in ds]).astype("float32")
    return softmax(logits / temperature, axis=1), logits


def evaluate_external(probs, ext_rows: pd.DataFrame, signoff: dict, class_names, threshold) -> dict:
    """probs aligned with ext_rows. Returns metrics for signed-off classes only."""
    res = {"signed_off_classes": signoff, "clear_skin_metrics": "NOT EVALUATED: no verified Clear Skin ground truth in the external dataset"}
    if not signoff:
        res["status"] = "SKIPPED: no external class has been signed off (mapping not verified)"
        return res
    lab = ext_rows["labelset"].values
    n_labels = ext_rows["n_labels"].values
    sel = np.array([(l in signoff) and n == 1 for l, n in zip(lab, n_labels)])
    res["n_multilabel_excluded"] = int(sum((l.split("|")[0] in signoff) and n > 1 for l, n in zip(lab, n_labels)))
    if sel.sum() == 0:
        res["status"] = "SKIPPED: no single-label images for the signed-off classes"
        return res
    y = np.array([class_names.index(signoff[l]) for l in lab[sel]])
    p = probs[sel]
    pred = p.argmax(1)
    correct = pred == y                      # anything outside the verified target (incl. other classes) is wrong
    conf = p.max(1)
    res["status"] = "EVALUATED"
    res["n_evaluated"] = int(sel.sum())
    res["accuracy_all_six_outputs"] = float(correct.mean())
    per = {}
    for t in sorted(set(y)):
        m = y == t
        per[class_names[t]] = {"n": int(m.sum()), "recall_top1": float(correct[m].mean()),
                               "mean_prob_target": float(p[m, t].mean()),
                               "predicted_distribution": {class_names[k]: int((pred[m] == k).sum()) for k in range(len(class_names))}}
    res["per_class"] = per
    res["macro_recall_verified_classes"] = float(np.mean([v["recall_top1"] for v in per.values()]))
    present = sorted(set(y))
    if len(present) >= 2:
        res["roc_auc_ovr_per_verified_class"] = {
            class_names[t]: float(skm.roc_auc_score((y == t).astype(int), p[:, t])) for t in present}
    accepted = conf >= threshold
    res["confidence_threshold"] = threshold
    res["coverage_at_threshold"] = float(accepted.mean())
    res["accuracy_on_accepted"] = float(correct[accepted].mean()) if accepted.any() else None
    res["note"] = ("Precision / F1 / MCC are not reported: the external set contains only the signed-off classes, "
                   "so false positives for the other classes cannot be measured. Predictions of non-target classes "
                   "(including Clear_Skin) are counted as incorrect.")
    return res


def prediction_table(probs, ext_rows, class_names, signoff):
    t = ext_rows[["uid", "rel_path", "labelset", "n_labels"]].copy().reset_index(drop=True)
    t["signed_off"] = [l in signoff and n == 1 for l, n in zip(t["labelset"], t["n_labels"])]
    for k, c in enumerate(class_names):
        t[f"p_{c}"] = probs[:, k]
    t["pred"] = [class_names[i] for i in probs.argmax(1)]
    return t
