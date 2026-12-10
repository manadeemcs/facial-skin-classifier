"""Final completion report. Everything numeric is READ from artifact files written by actual executions; steps whose
artifacts are missing are reported as NOT RUN. Nothing is filled in from memory or defaults."""
import time
from pathlib import Path

import pandas as pd

from .utils import load_json


def _tree(root: Path, max_depth=3, skip=("__pycache__", ".ipynb_checkpoints", "raw_zips", "cache")):
    lines = []

    def walk(d, depth):
        items = sorted(d.iterdir(), key=lambda p: (p.is_file(), p.name))
        for p in items:
            if p.name in skip or p.name.startswith("."):
                continue
            lines.append("  " * depth + p.name + ("/" if p.is_dir() else ""))
            if p.is_dir() and depth < max_depth:
                walk(p, depth + 1)

    lines.append(root.name + "/")
    walk(root, 1)
    return "\n".join(lines[:200])


def _md_table(df: pd.DataFrame, floatfmt=3) -> str:
    if df is None or len(df) == 0:
        return "_none_"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.{floatfmt}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def build_report(ctx, code_dir=None) -> str:
    P = ctx.paths
    R = P.reports
    L = []
    add = L.append
    add("# Final completion report")
    add(f"_Generated {time.strftime('%Y-%m-%d %H:%M:%S')} from artifacts in `{P.artifacts}`. Values are read from files "
        "written by executed steps; missing steps are marked NOT RUN._\n")
    add("> Educational deep-learning / computer-vision project. Predictions are NOT medical diagnoses and must not "
        "replace professional dermatological assessment.\n")

    add("## 1. Project directory structure")
    add("```\n" + _tree(P.root if P.root.exists() else P.artifacts) + "\n```")
    if code_dir and Path(code_dir).exists():
        add("Code:\n```\n" + _tree(Path(code_dir).resolve(), 2) + "\n```")

    add("\n## 2. Dataset verification summary")
    dl = load_json(R / "download_info.json")
    add("**Downloads:** " + (", ".join(f"{k}: {v['n_images']} images" for k, v in dl.items()) if dl else "NOT RUN (or datasets supplied manually)"))
    ex = load_json(R / "dataset_exploration.json")
    if ex:
        for ds, a in ex["audit"].items():
            add(f"- **{ds}**: {a['n_images']} images; labels {a['label_counts']}; status {a['map_status_counts']}; "
                f"multi-label images: {a['n_multi_label']} ({a['multi_label_fraction']:.1%})")
    q = load_json(R / "image_quality_report.json")
    if q:
        add(f"- Quality control: corrupt={q['corrupt']}, rejected per dataset={q['qc_rejected_by_dataset']}, reasons={q['qc_reason_counts']}")
    d = load_json(R / "duplicate_report.json")
    if d:
        add(f"- Duplicates: exact removed={d['n_exact_duplicate_images_removed']}, external images excluded for overlap="
            f"{d['n_external_overlap_excluded']}, label-conflict removals={d['n_label_conflict_removed']}, "
            f"near-duplicate groups={d['n_groups_with_multiple_images']} ({d['n_images_in_multi_groups']} images), "
            f"cross-dataset groups={d['n_cross_dataset_groups']}")
    c = load_json(R / "clear_skin_qc_report.json")
    if c:
        add(f"- Clear Skin QC: candidates={c['n_candidates']}, accepted={c['n_accepted']}, rejected={c['n_rejected']} "
            f"({c['rejection_reasons']}), screening model used={c['screen_used']} (5-class val acc={c.get('screen_val_acc_5class')}). "
            f"{c.get('screen_note', '')}\n  - Limitation: {c['limitation']}")
    fc = load_json(R / "final_class_counts.json")
    sp = load_json(R / "split_report.json")
    if fc:
        add(f"- Final six-class counts: {fc}")
    if sp:
        add(f"- Split counts: {sp['split_counts']}; subject ids available: {sp['subject_ids_available']}. {sp['note']}")
    sb = load_json(R / "source_bias_pretraining.json")
    if sb:
        add(f"- **Source-bias probes** (chance balanced accuracy = {sb['metadata_probe']['chance_balanced_accuracy']:.3f}): "
            f"file-metadata probe = {sb['metadata_probe']['balanced_accuracy']:.3f} (Clear-vs-rest AUC {sb['metadata_probe'].get('clear_vs_rest_roc_auc')}), "
            f"preprocessed-pixel probe = {sb['pixel_probe_after_preprocessing']['balanced_accuracy']:.3f} "
            f"(AUC {sb['pixel_probe_after_preprocessing'].get('clear_vs_rest_roc_auc')}). {sb['interpretation']}")
    chk = load_json(R / "verification_checks.json", [])
    if chk:
        t = pd.DataFrame(chk)[["name", "passed", "critical", "detail"]]
        t["detail"] = t["detail"].str.slice(0, 110)
        add("\n**Automatic verification checks** (passed=False & critical=False are warnings):\n\n" + _md_table(t))

    add("\n## 3. Training completion status")
    rows = []
    for m in ctx.cfg["train"]["models"]:
        st = load_json(P.models / m / "train_state.json")
        rows.append({"model": m, "status": "COMPLETE" if st and st.get("complete") else ("PARTIAL" if st else "NOT RUN"),
                     "epochs": {k: len(v.get("loss", [])) for k, v in (st or {}).get("history", {}).items()},
                     "train_seconds": round(st.get("seconds", 0)) if st else None})
    add(_md_table(pd.DataFrame(rows)))

    add("\n## 4. Internal evaluation (identical held-out test samples)")
    comp = R / "model_comparison.csv"
    if comp.exists():
        cdf = pd.read_csv(comp)
        add(_md_table(cdf.round(4)))
        for m in ctx.cfg["train"]["models"]:
            ev = load_json(R / f"evaluation_{m}.json")
            if ev:
                add(f"\n**{m}** - temperature {ev['temperature']:.3f}; ECE {ev['ece_before_calibration']:.3f} -> "
                    f"{ev['ece_after_calibration']:.3f}; params {ev['params']['total']:,}; "
                    f"size {ev['model_size_mb']:.1f} MB; occlusion probe (acc): full {ev['occlusion_probe']['full']['accuracy']:.3f}, "
                    f"centre-only {ev['occlusion_probe']['centre_only']['accuracy']:.3f}, border-only {ev['occlusion_probe']['border_only']['accuracy']:.3f} "
                    f"(chance {ev['occlusion_probe']['chance']:.3f}). Figures: confusion_{m}.png, training_curves_{m}.png, reliability_{m}.png")
    else:
        add("NOT RUN")

    add("\n## 5. External evaluation (dataset 2; verified classes only)")
    e = load_json(R / "external_evaluation.json")
    if e:
        add(f"Signed-off mapping: {e['signed_off'] or 'NONE - external metrics skipped by design'}; external images eligible: "
            f"{e['n_external_eligible']}; excluded for overlap with training sources: {e['n_external_excluded_overlap']}")
        for m, r in e["models"].items():
            if r.get("status") == "EVALUATED":
                add(f"- **{m}**: n={r['n_evaluated']}, top-1 accuracy over all six outputs={r['accuracy_all_six_outputs']:.3f}, "
                    f"macro recall={r['macro_recall_verified_classes']:.3f}, per class="
                    f"{ {k: round(v['recall_top1'], 3) for k, v in r['per_class'].items()} }")
            else:
                add(f"- **{m}**: {r.get('status')}")
        add("- Clear Skin external metrics: NOT EVALUATED (no verified ground truth). Pigmentation is never treated as Dark_Spots.")
    else:
        add("NOT RUN")

    add("\n## 6. Model comparison / selection")
    sel = load_json(R / "model_selection.json")
    add(f"Selected model: **{sel['selected_model']}** ({sel['criterion']})" if sel else "NOT RUN")

    add("\n## 7. Grad-CAM examples")
    g = load_json(R / "gradcam_summary.json")
    add("\n".join(f"- {m}: {v['n_generated']} overlays, finite={v['all_finite']} -> `{Path(v['png']).name}`" for m, v in g.items()) if g else "NOT RUN")

    add("\n## 8. Streamlit")
    add("```\npip install -r requirements.txt\nSKIN_EXPORT_DIR=<path to artifacts/export> streamlit run app/streamlit_app.py\n```")

    add("\n## 9. Known limitations and unresolved issues")
    for s in [
        "Clear Skin has no ground-truth annotation: 'normal skin type' images are candidates filtered by automated QC; hidden blemishes may remain.",
        "Clear Skin comes from a different dataset than the other five classes: source/acquisition cues are perfectly confounded with the class. Probes above measure this; stratified splitting does not remove domain leakage.",
        "No subject identifiers are provided: same-person leakage can only be approximated through duplicate / near-duplicate / embedding-proximity groups.",
        "Single-label classification: images showing several conditions cannot be represented (multi-label images are excluded; see exploration report).",
        "External evaluation covers only signed-off classes; precision/F1 for non-target classes cannot be measured there; Clear Skin and Blackheads/Dark_Spots have no verified external ground truth.",
        "Face / skin-colour validation is heuristic (frontal Haar detector, YCrCb skin colour) and can be biased by skin tone and lighting; it does not guarantee sufficient skin detail.",
        "Softmax probabilities (even temperature-calibrated on validation data) are not guarantees of correctness.",
        "Resume after disconnection restores model weights and epoch counters; optimizer state is restored only from the saved .keras file, early-stopping patience restarts.",
    ]:
        add(f"- {s}")
    return "\n".join(L)


def write_report(ctx, code_dir=None):
    txt = build_report(ctx, code_dir)
    (ctx.paths.reports / "final_report.md").write_text(txt)
    return txt
