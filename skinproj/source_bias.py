"""Source / domain-bias investigation. The Clear Skin class comes from a different dataset than the five condition
classes, so any source-specific cue (resolution, compression, colour cast, framing, sharpness) is perfectly confounded
with the class. These probes MEASURE how separable the classes are from non-skin-content cues; they cannot prove the
absence of shortcut learning, and stratified splitting does not remove this domain leakage."""
import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold


def _cv_probe(X, y, groups, seed, n_splits=5, n_classes=None):
    sg = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = np.zeros(len(y), dtype=int)
    proba = np.zeros((len(y), n_classes))
    for tr, te in sg.split(X, y, groups):
        rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed, class_weight="balanced")
        rf.fit(X[tr], y[tr])
        pp = rf.predict_proba(X[te])
        proba[np.ix_(te, rf.classes_)] = pp
        pred[te] = rf.classes_[pp.argmax(1)]
    return pred, proba


def _summarise(y, pred, proba, class_names, clear_idx):
    out = {"balanced_accuracy": float(skm.balanced_accuracy_score(y, pred)),
           "chance_balanced_accuracy": 1.0 / len(class_names),
           "per_class_recall": {c: float(((pred == k) & (y == k)).sum() / max((y == k).sum(), 1)) for k, c in enumerate(class_names)}}
    if (y == clear_idx).any() and (y != clear_idx).any():
        out["clear_vs_rest_roc_auc"] = float(skm.roc_auc_score((y == clear_idx).astype(int), proba[:, clear_idx]))
    return out


def metadata_probe(train_df: pd.DataFrame, class_names, clear_class, seed):
    """Can the class be predicted from RAW FILE metadata alone (no skin content)? Uses the pre-resize file properties."""
    d = train_df
    X = np.column_stack([d["width"], d["height"], d["width"] / d["height"], np.log1p(d["file_bytes"]),
                         d["file_bytes"] / (d["width"] * d["height"]), d["mean_r"], d["mean_g"], d["mean_b"],
                         d["contrast"], np.log1p(d["blur"]), (d["fmt"] == "JPEG").astype(int)])
    y = d["label"].values
    pred, proba = _cv_probe(X, y, d["split_group"].values, seed, n_classes=len(class_names))
    r = _summarise(y, pred, proba, class_names, class_names.index(clear_class))
    r["features"] = "width,height,aspect,log file size,bytes/pixel,mean RGB,contrast,log sharpness,is_jpeg"
    r["sources_per_class"] = d.groupby("label")["dataset"].agg(lambda s: sorted(set(s))).rename(lambda k: class_names[k]).to_dict()
    return r


def pixel_probe(images, cache_idx, y, groups, class_names, clear_class, seed):
    """Can the class be predicted from crude low-level statistics of the PREPROCESSED 224x224 images?"""
    import cv2
    feats = []
    for i in cache_idx:
        im = np.asarray(images[int(i)])
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(g, cv2.CV_64F).var()
        small = cv2.resize(g, (8, 8), interpolation=cv2.INTER_AREA).ravel() / 255.0
        feats.append(np.concatenate([im.reshape(-1, 3).mean(0), im.reshape(-1, 3).std(0), [np.log1p(lap)], small]))
    X = np.array(feats)
    y = np.asarray(y)
    pred, proba = _cv_probe(X, y, groups, seed, n_classes=len(class_names))
    r = _summarise(y, pred, proba, class_names, class_names.index(clear_class))
    r["features"] = "RGB mean/std, log Laplacian variance, 8x8 grey thumbnail"
    return r


def occlusion_probe(model, images, test_idx, y_test, class_names, batch=64):
    """After training: accuracy when only the border ring or only the central region of each test image is visible.
    High border-only accuracy (well above chance) is a warning that the model may exploit non-skin / framing cues."""
    from scipy.special import softmax
    size = images.shape[1]
    lo, hi = int(size * 0.2), int(size * 0.8)
    res = {}
    y_test = np.asarray(y_test)
    for mode in ["full", "centre_only", "border_only"]:
        preds = []
        for a in range(0, len(test_idx), batch):
            x = np.asarray(images[np.asarray(test_idx[a:a + batch])]).astype("float32").copy()
            if mode == "centre_only":
                mask = np.zeros(x.shape[1:3], bool)
                mask[lo:hi, lo:hi] = True
                x[:, ~mask] = 124.0
            elif mode == "border_only":
                x[:, lo:hi, lo:hi] = 124.0
            preds.append(model.predict_on_batch(x).argmax(1))
        p = np.concatenate(preds)
        res[mode] = {"accuracy": float((p == y_test).mean()),
                     "balanced_accuracy": float(skm.balanced_accuracy_score(y_test, p))}
    res["chance"] = 1.0 / len(class_names)
    return res
