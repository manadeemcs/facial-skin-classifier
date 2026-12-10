"""Command-line runner (same steps as the notebook).
  python scripts/run_pipeline.py --config configs/config.yaml --steps all
  python scripts/run_pipeline.py --steps discover,analyze,dedup,cache,embed,clear,split,bias,train,evaluate,external,gradcam,export,report
Datasets must already be extracted to <work_root>/extracted/{conditions,external,skintype} unless `download` is run
(needs Kaggle credentials)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from skinproj import pipeline as P                # noqa: E402
from skinproj.report import write_report          # noqa: E402

STEPS = {
    "download": P.step_download, "discover": P.step_discover, "analyze": P.step_analyze, "dedup": P.step_dedup,
    "cache": P.step_cache, "embed": P.step_embedding_groups, "clear": P.step_clear_skin, "split": P.step_split,
    "bias": P.step_source_bias, "train": P.step_train, "evaluate": P.step_evaluate,
    "review_external": P.step_external_review, "external": P.step_external, "gradcam": P.step_gradcam,
    "export": P.step_export,
}
ORDER = list(STEPS)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--steps", default="all")
    a = ap.parse_args()
    ctx = P.Ctx(config_path=a.config)
    steps = ORDER if a.steps == "all" else a.steps.split(",")
    for s in steps:
        if s == "report":
            continue
        print(f"\n######## {s}")
        STEPS[s](ctx)
    print(write_report(ctx, Path(__file__).resolve().parent.parent))
