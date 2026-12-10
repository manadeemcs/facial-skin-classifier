"""End-to-end orchestration. Every step reads/writes artifacts on disk (Drive), so a Colab disconnect only costs the
current step; finished steps are skipped on re-run unless force=True."""
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import DISCLAIMER
from .config import Paths, load_config
from .utils import Checks, VerificationError, load_json, log, save_environment, save_json, set_seed

DATASETS = ["conditions", "external", "skintype"]
NUMERIC_COLS = ["uid", "n_labels", "width", "height", "file_bytes", "blur", "brightness", "contrast", "skin_frac",
                "face_frac", "mean_r", "mean_g", "mean_b", "nn_phash_dist", "dup_group", "dup_group_size", "leak_group",
                "exact_dup_count", "cache_idx", "screen_max_prob"]


class Ctx:
    def __init__(self, cfg=None, config_path=None, overrides=None):
        self.cfg = cfg or load_config(config_path, overrides)
        self.paths = Paths(self.cfg).ensure()
        self.checks = Checks(self.paths.reports / "verification_checks.json")
        self.classes = self.cfg["classes"]
        self.size = self.cfg["image_size"]
        set_seed(self.cfg["seed"], self.cfg["train"].get("deterministic_ops", False))
        save_json(self.cfg, self.paths.manifests / "config_used.json")
        save_environment(self.paths.reports / "environment.json")

    # ---- manifest io
    def load_master(self) -> pd.DataFrame:
        df = pd.read_csv(self.paths.master_csv, keep_default_na=False, low_memory=False)
        if "ok" in df:
            df["ok"] = _bool(df["ok"])
        if "face_found" in df:
            df["face_found"] = _bool(df["face_found"])
        for c in NUMERIC_COLS:
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df

    def save_master(self, df):
        df.to_csv(self.paths.master_csv, index=False)

    def hashes(self):
        z = np.load(self.paths.manifests / "hashes.npz")
        return {k: z[k] for k in z.files}

    def images(self):
        from .data import open_cache
        self.restore_cache()
        return open_cache(self.paths.cache_file(self.size))

    def restore_cache(self):
        local, drive = self.paths.cache_file(self.size), self.paths.cache_drive / self.paths.cache_file(self.size).name
        if not local.exists() and drive.exists():
            log("restoring image cache from Drive ...")
            shutil.copy(drive, local)

    def dataset_root(self, name):
        return self.paths.extracted / name


def _bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


# ---------------------------------------------------------------------------------------------- 1-4 download
def step_download(ctx: Ctx):
    from .kaggle_utils import download_dataset, setup_kaggle_auth
    setup_kaggle_auth()
    info = {}
    for name in DATASETS:
        info[name] = download_dataset(ctx.cfg["kaggle"][name], ctx.paths.raw_zips, ctx.dataset_root(name))
        ctx.checks.add(f"download: {name} complete", info[name]["n_images"] > 0, f"{info[name]['n_images']} images")
    save_json(info, ctx.paths.reports / "download_info.json")
    return info


# ---------------------------------------------------------------------------------------------- 5 explore
def step_discover(ctx: Ctx, force=False):
    from .discovery import describe_structure, discover, label_audit, map_labels
    if ctx.paths.master_csv.exists() and not force:
        return ctx.load_master()
    frames, structure = [], {}
    for name in DATASETS:
        root = ctx.dataset_root(name)
        structure[name] = describe_structure(root)
        print(f"\n===== {name} ({ctx.cfg['kaggle'][name]}) =====\n{structure[name]}")
        frames.append(discover(root, name))
    master = pd.concat(frames, ignore_index=True)
    master.insert(0, "uid", np.arange(len(master)))
    master = map_labels(master, ctx.cfg)
    audit = label_audit(master, ctx.cfg)
    save_json({"structure": structure, "audit": audit}, ctx.paths.reports / "dataset_exploration.json")
    cond = master[master["dataset"] == "conditions"]
    found = set(cond.loc[cond["map_status"] == "ok", "mapped_class"])
    needed = set(ctx.classes) - {ctx.cfg["clear_class"]}
    ctx.checks.add("labels: all five condition classes found in dataset 1 after mapping", needed <= found,
                   f"found={sorted(found)} missing={sorted(needed - found)}; raw labels={cond['labelset'].value_counts().to_dict()}")
    unm = (~cond["map_status"].isin(["ok", "multi_label", "no_label"])).mean()
    ctx.checks.add("labels: unmapped raw labels in dataset 1 (<=2% of images)", unm <= 0.02,
                   f"{unm:.1%} unmapped: {audit['conditions']['unmapped']} - add them to label_maps or fix the mapping")
    ctx.checks.add("labels: single-label assumption (dataset 1 multi-label share below threshold)",
                   not audit["conditions"]["multilabel_recommended"],
                   f"{audit['conditions']['n_multi_label']} multi-label images "
                   f"({audit['conditions']['multi_label_fraction']:.1%}); multi-label images are EXCLUDED from the "
                   "single-label classifier - consider multilabel classification if this share is large", critical=False)
    ctx.checks.add("labels: Clear Skin candidates exist in dataset 3",
                   (master["map_status"] == "clear_candidate").sum() > 0,
                   f"{(master['map_status'] == 'clear_candidate').sum()} candidates; raw labels={master[master.dataset == 'skintype']['labelset'].value_counts().to_dict()}")
    ctx.save_master(master)
    return master


# ---------------------------------------------------------------------------------------------- 6 quality
def step_analyze(ctx: Ctx, force=False):
    from .quality import analyze_images, qc_reasons
    master = ctx.load_master()
    if "sha256" in master.columns and not force:
        return master
    an, hashes = analyze_images(master, ctx.cfg["qc"]["analysis_side"], ctx.cfg["qc"]["workers"])
    master = pd.concat([master, an], axis=1)
    master["ok"] = master["ok"].astype(bool)   # (in-memory frame from concat: real bools)
    master["qc_reasons"] = [qc_reasons(r, ctx.cfg) for _, r in master.iterrows()]
    master["qc_status"] = np.where(master["qc_reasons"] == "", "accepted", "rejected")
    cand = master["map_status"] == "clear_candidate"
    master["clear_filter_reasons"] = ""
    master.loc[cand, "clear_filter_reasons"] = [qc_reasons(r, ctx.cfg, strict_clear=True) for _, r in master[cand].iterrows()]
    np.savez_compressed(ctx.paths.manifests / "hashes.npz", **hashes)
    ctx.save_master(master)
    rep = {"corrupt": int((~master["ok"]).sum()),
           "qc_rejected_by_dataset": master[master["qc_status"] == "rejected"].groupby("dataset").size().to_dict(),
           "qc_reason_counts": master.loc[master["qc_reasons"] != "", "qc_reasons"].str.split(";").explode().value_counts().to_dict(),
           "per_dataset_stats": {ds: g[["width", "height", "file_bytes", "blur", "brightness", "contrast", "skin_frac"]].describe().round(2).to_dict()
                                 for ds, g in master[master["ok"]].groupby("dataset")}}
    save_json(rep, ctx.paths.reports / "image_quality_report.json")
    ctx.checks.add("quality: images analysed", len(master) == len(an), f"{int(master['ok'].sum())}/{len(master)} decodable", critical=True)
    return master


# ---------------------------------------------------------------------------------------------- 7 dedup
def step_dedup(ctx: Ctx, force=False):
    from .dedup import duplicate_report, run_dedup
    master = ctx.load_master()
    if "dup_group" in master.columns and not force:
        return master
    out = run_dedup(master, ctx.hashes(), ctx.cfg)
    rep = duplicate_report(out)
    save_json(rep, ctx.paths.reports / "duplicate_report.json")
    kept = out[(out["dedup_status"] == "keep") & out["ok"]]
    ctx.checks.add("dedup: no exact duplicate remains among kept images", kept["sha256"].is_unique,
                   f"{rep['n_exact_duplicate_images_removed']} exact duplicates removed")
    ctx.checks.add("dedup: near-duplicate groups formed (informational)", True,
                   f"{rep['n_groups_with_multiple_images']} groups / {rep['n_images_in_multi_groups']} images, "
                   f"cross-dataset groups={rep['n_cross_dataset_groups']}, largest={rep['largest_group_size']}", critical=False)
    ctx.checks.add("dedup: largest duplicate group is small (<5% of images)",
                   rep["largest_group_size"] <= 0.05 * rep["n_images"], f"largest group={rep['largest_group_size']} - "
                   "large groups usually mean the pHash threshold merges unrelated smooth-skin images", critical=False)
    ctx.save_master(out)
    return out


# ---------------------------------------------------------------------------------------------- 8 cache
def eligible_mask(m: pd.DataFrame) -> pd.Series:
    base = _bool(m["ok"]) & (m["qc_status"] == "accepted") & (m["dedup_status"] == "keep")
    cond = (m["dataset"] == "conditions") & (m["map_status"] == "ok")
    clear = (m["dataset"] == "skintype") & (m["map_status"] == "clear_candidate")
    ext = (m["dataset"] == "external") & m["map_status"].isin(["ok", "ext_unmapped_by_policy"])
    return base & (cond | clear | ext)


def step_cache(ctx: Ctx, force=False):
    from .data import build_cache, open_cache
    master = ctx.load_master()
    cache_file = ctx.paths.cache_file(ctx.size)
    ctx.restore_cache()
    if "cache_idx" in master.columns and cache_file.exists() and not force:
        return master
    el = eligible_mask(master)
    master["cache_idx"] = -1
    master.loc[el, "cache_idx"] = np.arange(int(el.sum()))
    paths = master.loc[el, "path"].tolist()
    fails = build_cache(paths, cache_file, ctx.size, ctx.cfg["qc"]["workers"])
    arr = open_cache(cache_file)
    ctx.checks.add("cache: all eligible images preprocessed", len(fails) == 0 and arr.shape[0] == len(paths),
                   f"shape={arr.shape}, failures={fails[:3]}")
    ctx.checks.add("cache: images are not blank", float(np.asarray(arr[: min(64, len(arr))]).std()) > 1.0, "pixel std > 1")
    shutil.copy(cache_file, ctx.paths.cache_drive / cache_file.name)
    ctx.save_master(master)
    return master


def step_embedding_groups(ctx: Ctx, force=False):
    """Widen leakage groups with ImageNet-embedding proximity (proxy for same subject / session)."""
    from .dedup import merge_extra_groups
    from .embeddings import embed, proximity_pairs
    master = ctx.load_master()
    if "leak_group" in master.columns and (master["leak_group"] != master["dup_group"]).any() and not force:
        return master
    d = ctx.cfg["dedup"]
    if not d["embedding_groups"] or not ctx.cfg["train"]["pretrained"]:
        master["leak_group"] = master["dup_group"]
        ctx.save_master(master)
        ctx.checks.add("leakage: embedding-proximity groups", False,
                       "SKIPPED (disabled or no pretrained weights): subject-level leakage cannot be excluded without "
                       "subject ids", critical=False)
        return master
    images = ctx.images()
    el = master[master["cache_idx"] >= 0]
    emb = embed(images, el["cache_idx"].values, ctx.size, pretrained=True)
    pairs, thr, largest = proximity_pairs(emb, d["embedding_cosine"], el["uid"].values, el["dup_group"].values,
                                          d["embedding_max_group_fraction"])
    out = merge_extra_groups(master, pairs)
    save_json({"threshold": thr, "n_pairs": len(pairs), "largest_component_fraction": largest},
              ctx.paths.reports / "embedding_groups.json")
    ctx.checks.add("leakage: embedding-proximity groups formed", True, f"thr={thr:.3f} pairs={len(pairs)} largest={largest:.2%}", critical=False)
    ctx.save_master(out)
    return out


# ---------------------------------------------------------------------------------------------- 9 clear skin
def step_clear_skin(ctx: Ctx, force=False):
    from .clear_skin import apply_manual_overrides, contact_sheet, decide_clear, screen_candidates
    master = ctx.load_master()
    if "clear_status" in master.columns and not force:
        return master
    cfg = ctx.cfg
    images = ctx.images()
    cand = master[master["map_status"] == "clear_candidate"].copy()
    ctx.checks.add("clear skin: candidate pool exists", len(cand) > 0, f"{len(cand)} candidates")
    # rows removed earlier (dedup / base QC) never entered the cache
    pre = cand["dedup_status"].ne("keep") | cand["qc_status"].ne("accepted") | ~_bool(cand["ok"])
    master.loc[cand.index[pre], "clear_filter_reasons"] = [
        (r["clear_filter_reasons"] or r["qc_reasons"] or r["dedup_reason"] or "removed_earlier") for _, r in cand[pre].iterrows()]
    cand = master.loc[cand.index]
    ok_index = list(cand.index[(cand["clear_filter_reasons"] == "") & (cand["cache_idx"] >= 0)])
    cand_index = list(cand.index)
    # --- screening with a 5-condition model
    probs, val_acc = None, None
    if cfg["clear_skin"]["screen_with_condition_model"] and ok_index:
        cond = master[(master["dataset"] == "conditions") & (master["cache_idx"] >= 0)]
        cl = [c for c in ctx.classes if c != cfg["clear_class"]]
        rows = pd.DataFrame({"cache_idx": cond["cache_idx"].values, "y": [cl.index(c) for c in cond["mapped_class"]],
                             "group": cond["leak_group"].values if "leak_group" in cond else cond["dup_group"].values})
        scr = screen_candidates(images, rows, pd.DataFrame({"cache_idx": master.loc[ok_index, "cache_idx"].values}),
                                cfg, cfg["seed"], ctx.size, cfg["train"]["batch_size"])
        probs, val_acc = scr["probs"], scr["val_acc"]
    master, rep = decide_clear(master, cand_index, ok_index, probs, val_acc, cfg)
    master, n_manual = apply_manual_overrides(master, ctx.paths.review / "clear_skin_manual_review.csv")
    rep["n_manual_overrides"] = n_manual
    acc = master[(master["map_status"] == "clear_candidate") & (master["clear_status"] == "accepted")]
    rej = master[(master["map_status"] == "clear_candidate") & (master["clear_status"] == "rejected")]
    rep.update({"n_accepted": int(len(acc)), "n_rejected": int(len(rej)),
                "rejection_reasons": rej["clear_reason"].str.replace(r"manual:.*", "manual", regex=True).value_counts().to_dict(),
                "raw_labels_used": cfg["clear_source_labels"],
                "limitation": "No ground-truth Clear Skin annotation exists: 'normal skin type' images are only "
                              "CANDIDATES. Automated filters + a 5-condition screening model reduce, but cannot "
                              "eliminate, hidden blemishes; manual review of the contact sheets is recommended "
                              "(override CSV: review/clear_skin_manual_review.csv)."})
    save_json(rep, ctx.paths.reports / "clear_skin_qc_report.json")
    master.loc[:, ["uid", "rel_path", "clear_status", "clear_reason", "screen_max_prob", "clear_filter_reasons"]] \
        .loc[master["map_status"] == "clear_candidate"].to_csv(ctx.paths.manifests / "clear_skin_accepted_rejected.csv", index=False)
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["clear_skin"]["contact_sheet_n"]
    for nm, df_ in [("accepted", acc), ("rejected", rej)]:
        pos = df_.loc[df_["cache_idx"] >= 0, "cache_idx"].values
        if len(pos):
            contact_sheet(images, rng.choice(pos, size=min(n, len(pos)), replace=False),
                          ctx.paths.review / f"clear_skin_{nm}_sample.png", f"Clear Skin {nm} sample (cache index shown)")
    ctx.checks.add("clear skin: accepted images available", len(acc) >= 10, f"accepted={len(acc)} rejected={len(rej)}")
    ctx.save_master(master)
    return master


# ---------------------------------------------------------------------------------------------- 10 splits
def step_split(ctx: Ctx, force=False):
    from .splits import make_splits, verify_splits
    tpath = ctx.paths.manifests / "training_manifest.csv"
    if tpath.exists() and not force:
        return pd.read_csv(tpath, keep_default_na=False)
    master = ctx.load_master()
    m = master[(master["cache_idx"] >= 0)]
    cond = m[(m["dataset"] == "conditions") & (m["map_status"] == "ok")].copy()
    cond["class_name"] = cond["mapped_class"]
    clear = m[(m["dataset"] == "skintype") & (m["clear_status"] == "accepted")].copy()
    clear["class_name"] = ctx.cfg["clear_class"]
    tm = pd.concat([cond, clear], ignore_index=True)
    tm["label"] = tm["class_name"].map({c: i for i, c in enumerate(ctx.classes)})
    counts = tm["class_name"].value_counts().to_dict()
    ctx.checks.add("labels: six-class mapping complete", set(counts) == set(ctx.classes) and tm["label"].notna().all(),
                   f"final class counts={counts}")
    tm["label"] = tm["label"].astype(int)
    tm = make_splits(tm, ctx.cfg, ctx.cfg["seed"])
    res = verify_splits(tm, ctx.hashes()["phash"], dict(zip(master["uid"], range(len(master)))), ctx.classes, ctx.cfg, ctx.checks)
    save_json({"split_counts": res["counts"], "checks": res,
               "subject_ids_available": bool(ctx.cfg["dedup"].get("subject_id_regex")),
               "note": "Subject identifiers are not provided by the datasets unless subject_id_regex is configured; "
                       "leakage control relies on duplicate / near-duplicate / embedding-proximity groups. "
                       "Stratified grouping does not eliminate domain (source) leakage."},
              ctx.paths.reports / "split_report.json")
    tm.to_csv(tpath, index=False)
    tm[["uid", "rel_path", "class_name", "label", "split", "split_group", "dataset"]].to_csv(
        ctx.paths.manifests / "split_assignments.csv", index=False)
    save_json({"class_names": ctx.classes, "class_to_index": {c: i for i, c in enumerate(ctx.classes)},
               "label_maps": ctx.cfg["label_maps"], "clear_source_labels": ctx.cfg["clear_source_labels"],
               "external_mapping": ctx.cfg["external_mapping"]}, ctx.paths.manifests / "class_mapping.json")
    save_json(counts, ctx.paths.reports / "final_class_counts.json")
    return tm


# ---------------------------------------------------------------------------------------------- 11 source bias
def step_source_bias(ctx: Ctx, force=False):
    from .source_bias import metadata_probe, pixel_probe
    out = ctx.paths.reports / "source_bias_pretraining.json"
    if out.exists() and not force:
        return load_json(out)
    tm = step_split(ctx)
    images = ctx.images()
    meta = metadata_probe(tm, ctx.classes, ctx.cfg["clear_class"], ctx.cfg["seed"])
    pix = pixel_probe(images, tm["cache_idx"].values, tm["label"].values, tm["split_group"].values, ctx.classes,
                      ctx.cfg["clear_class"], ctx.cfg["seed"])
    rep = {"metadata_probe": meta, "pixel_probe_after_preprocessing": pix,
           "interpretation": ("Balanced accuracy well above chance (1/6) from non-skin-content cues, or a high Clear-vs-rest "
                              "AUC, means the Clear Skin class (a different source) can be recognised from acquisition "
                              "artefacts. A deep model can exploit these shortcuts, so high internal accuracy on Clear "
                              "Skin must be interpreted with caution."),
           "clear_skin_source": "dataset 3 (skin-type dataset); all other classes: dataset 1 -> source and class are confounded"}
    save_json(rep, out)
    for nm, r in [("metadata", meta), ("pixel", pix)]:
        ctx.checks.add(f"source bias: {nm} probe balanced accuracy is not far above chance (<0.6)",
                       r["balanced_accuracy"] < 0.6,
                       f"bal_acc={r['balanced_accuracy']:.3f}, clear-vs-rest AUC={r.get('clear_vs_rest_roc_auc')}", critical=False)
    return rep


# ---------------------------------------------------------------------------------------------- 12-15 training
def step_train(ctx: Ctx, only=None):
    from . import models as M
    from .data import class_weights, make_dataset
    from .train import train_model
    tm = step_split(ctx)
    images = ctx.images()
    prec = M.configure_precision(ctx.cfg["train"])
    log(f"precision policy: {prec}; GPUs: {[g.name for g in __import__('tensorflow').config.list_physical_devices('GPU')]}")
    bs = ctx.cfg["train"]["batch_size"]
    tr, va = tm[tm["split"] == "train"], tm[tm["split"] == "val"]
    dtr = make_dataset(images, tr["cache_idx"].values, tr["label"].values, bs, True, ctx.cfg["seed"])
    dva = make_dataset(images, va["cache_idx"].values, va["label"].values, bs, False)
    cw = class_weights(tr["label"].values, len(ctx.classes))
    save_json(cw, ctx.paths.reports / "class_weights.json")
    states = {}
    for name in (only or ctx.cfg["train"]["models"]):
        set_seed(ctx.cfg["seed"], ctx.cfg["train"].get("deterministic_ops", False))
        st = train_model(name, ctx.cfg, ctx.paths.models / name, dtr, dva, cw, len(ctx.classes), ctx.size)
        states[name] = st
        ctx.checks.add(f"{name}: output dimension is {len(ctx.classes)}", st["output_shape"][-1] == len(ctx.classes), str(st["output_shape"]))
        ctx.checks.add(f"{name}: checkpoint saved", Path(st["final_checkpoint"]).exists(), st["final_checkpoint"])
        ctx.checks.add(f"{name}: checkpoint reloads with identical outputs", st["reload_max_abs_diff"] < 1e-2,
                       f"max |diff|={st['reload_max_abs_diff']:.2e}")
    return states


# ---------------------------------------------------------------------------------------------- 16, 18 evaluation
def _time_inference(model, images, idx, size, n=40):
    x1 = np.asarray(images[int(idx[0])]).astype("float32")[None]
    for _ in range(3):
        model.predict_on_batch(x1)
    t = time.perf_counter()
    for i in range(n):
        model.predict_on_batch(np.asarray(images[int(idx[i % len(idx)])]).astype("float32")[None])
    single = (time.perf_counter() - t) / n * 1000
    xb = np.asarray(images[np.asarray(idx[:min(32, len(idx))])]).astype("float32")
    model.predict_on_batch(xb)
    t = time.perf_counter()
    for _ in range(3):
        model.predict_on_batch(xb)
    batch = (time.perf_counter() - t) / (3 * len(xb)) * 1000
    return {"ms_per_image_batch1": single, "ms_per_image_batched": batch}


def step_evaluate(ctx: Ctx):
    import tensorflow as tf
    from . import metrics as K
    from . import models as M
    from .data import make_dataset
    from .source_bias import occlusion_probe
    from .train import merged_history
    tm = step_split(ctx)
    images = ctx.images()
    va, te = tm[tm["split"] == "val"], tm[tm["split"] == "test"]
    bs = ctx.cfg["train"]["batch_size"]
    dva = make_dataset(images, va["cache_idx"].values, va["label"].values, bs, False)
    dte = make_dataset(images, te["cache_idx"].values, te["label"].values, bs, False)
    test_hash = hashlib.sha1(",".join(map(str, te["uid"].tolist())).encode()).hexdigest()
    rows, results = [], {}
    device = (tf.config.list_physical_devices("GPU") or ["CPU"])[0]
    for name in ctx.cfg["train"]["models"]:
        mdir = ctx.paths.models / name
        st = load_json(mdir / "train_state.json")
        if not st or not st.get("complete"):
            log(f"[{name}] training not complete - skipped in evaluation")
            continue
        model = M.load_model(mdir / "final.keras")
        vl, tl = K.predict_logits(model, dva), K.predict_logits(model, dte)
        T = K.fit_temperature(vl, va["label"].values)           # validation data ONLY
        from scipy.special import softmax
        p_raw, p_cal = softmax(tl, axis=1), softmax(tl / T, axis=1)
        y = te["label"].values
        m_cal, m_raw = K.compute_metrics(y, p_cal, ctx.classes), K.compute_metrics(y, p_raw, ctx.classes)
        val_m = K.compute_metrics(va["label"].values, softmax(vl / T, axis=1), ctx.classes)
        hist, bounds = merged_history(st)
        K.plot_confusion(m_cal["confusion_matrix"], ctx.classes, ctx.paths.figures / f"confusion_{name}.png", name)
        K.plot_curves(hist, bounds, ctx.paths.figures / f"training_curves_{name}.png", name)
        K.plot_reliability(p_cal, y, ctx.paths.figures / f"reliability_{name}.png", f"{name} (calibrated, test)")
        speed = _time_inference(model, images, te["cache_idx"].values, ctx.size)
        occ = occlusion_probe(model, images, te["cache_idx"].values, y, ctx.classes)
        size_mb = (mdir / "final.keras").stat().st_size / 1e6
        res = {"model": name, "test_ids_sha1": test_hash, "n_test": int(len(te)), "temperature": T,
               "test_metrics_calibrated": m_cal, "ece_before_calibration": m_raw["ece"], "ece_after_calibration": m_cal["ece"],
               "log_loss_before": m_raw["log_loss"], "log_loss_after": m_cal["log_loss"],
               "val_metrics_calibrated": {k: v for k, v in val_m.items() if k not in ("confusion_matrix", "classification_report")},
               "coverage_accuracy_test": K.coverage_accuracy_table(p_cal, y),
               "params": M.count_params(model), "model_size_mb": size_mb, "inference": {**speed, "device": str(device)},
               "occlusion_probe": occ, "training_seconds": st.get("seconds"), "epochs_run": {k: len(v.get("loss", [])) for k, v in st["history"].items()}}
        save_json(res, ctx.paths.reports / f"evaluation_{name}.json")
        (ctx.paths.reports / f"classification_report_{name}.txt").write_text(m_cal["classification_report"])
        results[name] = res
        mm = m_cal
        rows.append({"model": name, "val_macro_f1": val_m["f1_macro"], "test_accuracy": mm["accuracy"],
                     "test_balanced_acc": mm["balanced_accuracy"], "test_macro_precision": mm["precision_macro"],
                     "test_macro_recall": mm["recall_macro"], "test_macro_f1": mm["f1_macro"],
                     "test_weighted_f1": mm["f1_weighted"], "test_mcc": mm["mcc"], "test_kappa": mm["cohen_kappa"],
                     "test_roc_auc_ovr": mm["roc_auc_ovr_macro"], "ece_cal": mm["ece"], "temperature": T,
                     "params": res["params"]["total"], "size_mb": size_mb,
                     "ms_per_img_b1": speed["ms_per_image_batch1"], "ms_per_img_batched": speed["ms_per_image_batched"],
                     "border_only_acc": occ["border_only"]["accuracy"], "centre_only_acc": occ["centre_only"]["accuracy"]})
    ctx.checks.add("evaluation: all architectures evaluated on identical test samples",
                   len({r["test_ids_sha1"] for r in results.values()}) == 1 and len(results) > 0,
                   f"{len(results)} models, test hash {test_hash[:10]}")
    comp = pd.DataFrame(rows)
    comp.to_csv(ctx.paths.reports / "model_comparison.csv", index=False)
    if len(comp):
        best = comp.sort_values("val_macro_f1", ascending=False).iloc[0]["model"]   # selection on VALIDATION only
        save_json({"selected_model": best, "criterion": "highest validation macro-F1 (test and external data not used)",
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ctx.paths.reports / "model_selection.json")
        _plot_comparison(comp, ctx.paths.figures / "model_comparison.png")
    ctx.checks.add("evaluation: internal evaluation completed", len(results) > 0, f"models={list(results)}")
    return comp


def _plot_comparison(comp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["test_accuracy", "test_balanced_acc", "test_macro_f1", "test_mcc", "test_kappa"]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(comp)
    for i, (_, r) in enumerate(comp.iterrows()):
        ax.bar(np.arange(len(cols)) + i * w, [r[c] for c in cols], w, label=r["model"])
    ax.set_xticks(np.arange(len(cols)) + w * (len(comp) - 1) / 2, [c.replace("test_", "") for c in cols])
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Internal test comparison (identical test samples)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- 17 external
def step_external_review(ctx: Ctx):
    """Write sample grids for every external label. Mapping must be inspected BEFORE sign-off."""
    from .external import review_grids
    master = ctx.load_master()
    ext = master[(master["dataset"] == "external") & (master["cache_idx"] >= 0)]
    grids = review_grids(ctx.images(), ext, ctx.paths.review)
    summary = ext.groupby("labelset").size().to_dict()
    log(f"external labels: {summary}\nreview grids: {grids}")
    return {"labels": summary, "grids": grids, "config_mapping": ctx.cfg["external_mapping"]}


def write_signoff(ctx: Ctx, verified: dict):
    """verified: {"acne": {"target": "Acne", "note": "...inspected 40 samples..."}, ...}. Saved for reproducibility."""
    save_json(verified, ctx.paths.artifacts / "external_mapping_signoff.json")


def step_external(ctx: Ctx):
    from . import models as M
    from .external import evaluate_external, load_signoff, predict_external, prediction_table
    master = ctx.load_master()
    ext = master[(master["dataset"] == "external") & (master["cache_idx"] >= 0)].reset_index(drop=True)
    sel = load_json(ctx.paths.reports / "model_selection.json")
    ctx.checks.add("external: model selection happened BEFORE external evaluation (validation only)", sel is not None,
                   "model_selection.json present" if sel else "run step_evaluate first")
    signoff = load_signoff(ctx.paths.artifacts / "external_mapping_signoff.json", ctx.cfg)
    images = ctx.images()
    out = {"signed_off": signoff, "n_external_eligible": int(len(ext)),
           "n_external_excluded_overlap": int(master["dedup_reason"].str.startswith("external_overlap").sum()),
           "models": {}}
    for name in ctx.cfg["train"]["models"]:
        ev = load_json(ctx.paths.reports / f"evaluation_{name}.json")
        mp = ctx.paths.models / name / "final.keras"
        if not ev or not mp.exists():
            continue
        model = M.load_model(mp)
        probs, _ = predict_external(model, images, ext, ctx.classes, ev["temperature"], ctx.cfg["train"]["batch_size"])
        ctx.checks.add(f"external: {name} returns six probabilities per image",
                       probs.shape == (len(ext), len(ctx.classes)) and np.allclose(probs.sum(1), 1, atol=1e-3), str(probs.shape))
        prediction_table(probs, ext, ctx.classes, signoff).to_csv(ctx.paths.reports / f"external_predictions_{name}.csv", index=False)
        res = evaluate_external(probs, ext, signoff, ctx.classes, ctx.cfg["inference"]["confidence_threshold"])
        # exploratory, NOT accuracy: prediction distribution on classes that are not mapped (e.g. pigmentation)
        un = ext[~ext["labelset"].isin(signoff.keys())]
        res["unmapped_or_unverified_prediction_distribution"] = {
            lab: {ctx.classes[k]: int((probs[un.index[un["labelset"] == lab]].argmax(1) == k).sum()) for k in range(len(ctx.classes))}
            for lab in un["labelset"].unique()}
        out["models"][name] = res
    save_json(out, ctx.paths.reports / "external_evaluation.json")
    ctx.checks.add("external: evaluation step completed", len(out["models"]) > 0,
                   "signed-off classes: " + (str(list(signoff.values())) if signoff else "NONE -> metrics skipped"), critical=False)
    return out


# ---------------------------------------------------------------------------------------------- 19 gradcam
def step_gradcam(ctx: Ctx):
    from . import models as M
    from .gradcam import gradcam_examples
    tm = step_split(ctx)
    images = ctx.images()
    te = tm[tm["split"] == "test"].reset_index(drop=True)
    X = np.asarray(images[te["cache_idx"].values])
    out = {}
    for name in ctx.cfg["train"]["models"]:
        mp = ctx.paths.models / name / "final.keras"
        if not mp.exists():
            continue
        model = M.load_model(mp)
        pred = model.predict(X.astype("float32"), batch_size=ctx.cfg["train"]["batch_size"], verbose=0).argmax(1)
        out[name] = gradcam_examples(model, name, X, te["label"].values, pred, ctx.classes,
                                     ctx.paths.figures / f"gradcam_{name}.png", ctx.cfg["gradcam"]["per_class"])
        ctx.checks.add(f"gradcam: {name} generated", out[name]["n_generated"] > 0 and out[name]["all_finite"], str(out[name]))
    save_json(out, ctx.paths.reports / "gradcam_summary.json")
    return out


# ---------------------------------------------------------------------------------------------- 22 export + app check
def step_export(ctx: Ctx):
    from PIL import Image
    from .inference import SkinPredictor, write_export
    sel = load_json(ctx.paths.reports / "model_selection.json")
    exported = []
    for name in ctx.cfg["train"]["models"]:
        ev = load_json(ctx.paths.reports / f"evaluation_{name}.json")
        mp = ctx.paths.models / name / "final.keras"
        if ev and mp.exists():
            write_export(ctx.paths.export, name, mp, ctx.classes, ctx.size, ev["temperature"],
                         ctx.cfg["inference"]["confidence_threshold"],
                         {"selected_by_validation": bool(sel and sel["selected_model"] == name)})
            exported.append(name)
    if sel:
        (ctx.paths.export / "default_model.txt").write_text(sel["selected_model"])
    save_json({"class_names": ctx.classes}, ctx.paths.export / "class_names.json")
    # Streamlit-compatibility check: load exactly as the app does and run a real prediction
    tm = step_split(ctx)
    row = tm[tm["split"] == "test"].iloc[0]
    img = Image.open(row["path"])
    for name in exported:
        p = SkinPredictor(ctx.paths.export / name)
        r = p.predict(img)
        okp = abs(sum(r["probabilities"].values()) - 1) < 1e-3 and len(r["probabilities"]) == len(ctx.classes)
        ctx.checks.add(f"app inference: {name} loads from export and predicts", okp,
                       f"pred={r['predicted_class']} conf={r['confidence']:.2f} uncertain={r['uncertain']}")
    return exported


# ---------------------------------------------------------------------------------------------- run all
def run_all(ctx: Ctx, download=True):
    if download:
        step_download(ctx)
    step_discover(ctx)
    step_analyze(ctx)
    step_dedup(ctx)
    step_cache(ctx)
    step_embedding_groups(ctx)
    step_clear_skin(ctx)
    step_split(ctx)
    step_source_bias(ctx)
    step_train(ctx)
    step_evaluate(ctx)
    step_external_review(ctx)
    step_external(ctx)
    step_gradcam(ctx)
    step_export(ctx)
