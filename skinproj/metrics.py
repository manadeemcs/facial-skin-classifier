"""Metrics, calibration (validation data only), reliability analysis and plots."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, log_softmax
from sklearn import metrics as skm


def predict_logits(model, ds) -> np.ndarray:
    return np.concatenate([model.predict_on_batch(x).astype("float32") for x, _ in ds], axis=0)


# ------------------------------------------------------------------ calibration
def fit_temperature(val_logits, val_y) -> float:
    """Temperature scaling fitted on VALIDATION logits only (minimises NLL)."""
    y = np.asarray(val_y)

    def nll(logT):
        lp = log_softmax(val_logits / np.exp(logT), axis=1)
        return -lp[np.arange(len(y)), y].mean()

    r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(10.0)), method="bounded")
    return float(np.exp(r.x))


def expected_calibration_error(probs, y, n_bins=15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def nll(probs, y):
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())


def coverage_accuracy_table(probs, y, thresholds=(0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    conf, pred = probs.max(1), probs.argmax(1)
    rows = []
    for t in thresholds:
        m = conf >= t
        rows.append({"threshold": t, "coverage": float(m.mean()),
                     "accuracy_on_accepted": float((pred[m] == y[m]).mean()) if m.any() else None})
    return rows


# ------------------------------------------------------------------ main metrics
def compute_metrics(y, probs, class_names) -> dict:
    y = np.asarray(y)
    K = len(class_names)
    pred = probs.argmax(1)
    labels = list(range(K))
    out = {
        "n_samples": int(len(y)),
        "accuracy": float(skm.accuracy_score(y, pred)),
        "balanced_accuracy": float(skm.balanced_accuracy_score(y, pred)),
        "precision_macro": float(skm.precision_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "recall_macro": float(skm.recall_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "f1_macro": float(skm.f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "precision_weighted": float(skm.precision_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        "recall_weighted": float(skm.recall_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        "f1_weighted": float(skm.f1_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        "mcc": float(skm.matthews_corrcoef(y, pred)),
        "cohen_kappa": float(skm.cohen_kappa_score(y, pred)),
        "log_loss": nll(probs, y),
        "ece": expected_calibration_error(probs, y),
    }
    p, r, f, s = skm.precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    per = {}
    for k, c in enumerate(class_names):
        auc = None
        if (y == k).any() and (y != k).any():
            auc = float(skm.roc_auc_score((y == k).astype(int), probs[:, k]))
        per[c] = {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]), "support": int(s[k]), "roc_auc_ovr": auc}
    out["per_class"] = per
    aucs = [v["roc_auc_ovr"] for v in per.values() if v["roc_auc_ovr"] is not None]
    out["roc_auc_ovr_macro"] = float(np.mean(aucs)) if len(aucs) == K else None
    out["confusion_matrix"] = skm.confusion_matrix(y, pred, labels=labels).tolist()
    out["classification_report"] = skm.classification_report(y, pred, labels=labels, target_names=class_names,
                                                             zero_division=0)
    return out


# ------------------------------------------------------------------ plots
def plot_confusion(cm, class_names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, mat, fmt, ttl in [(axes[0], cm, "d", "counts"), (axes[1], norm, ".2f", "row-normalised")]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
        ax.set_yticks(range(len(class_names)), class_names)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{title} ({ttl})")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_curves(history, bounds, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key in zip(axes, ["loss", "accuracy"]):
        if key in history:
            ax.plot(history[key], label=f"train {key}")
        if f"val_{key}" in history:
            ax.plot(history[f"val_{key}"], label=f"val {key}")
        for s, n in bounds[:-1]:
            ax.axvline(n - 0.5, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("epoch")
        ax.set_title(f"{title}: {key}")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_reliability(probs, y, path, title, n_bins=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean())
            ys.append(acc[m].mean())
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.plot(xs, ys, "o-")
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
