"""Resumable training (Colab-disconnect safe): per-stage 'last' + 'best' checkpoints and a JSON state file on Drive."""
import time
from pathlib import Path

import numpy as np
import keras

from . import models as M
from .utils import load_json, log, save_json


def stages_for(name, tcfg):
    c = tcfg[name]
    if name == "custom_cnn":
        return [{"name": "full", "epochs": c["epochs"], "lr": c["lr"], "mode": "all", "patience": c["patience"]}]
    return [
        {"name": "head", "epochs": c["head_epochs"], "lr": c["head_lr"], "mode": "head", "patience": c["patience"]},
        {"name": "finetune", "epochs": c["finetune_epochs"], "lr": c["finetune_lr"], "mode": "finetune",
         "unfreeze_last": c["unfreeze_last"], "patience": c["patience"]},
    ]


class SaveState(keras.callbacks.Callback):
    def __init__(self, state_path, state, stage, last_path):
        super().__init__()
        self.state_path, self.state, self.stage, self.last_path = state_path, state, stage, last_path

    def on_epoch_end(self, epoch, logs=None):
        logs = {k: float(v) for k, v in (logs or {}).items()}
        h = self.state["history"].setdefault(self.stage, {})
        for k, v in logs.items():
            h.setdefault(k, []).append(v)
        self.state["epochs_done"][self.stage] = epoch + 1
        if "val_loss" in logs:
            bv = self.state["best_val_loss"].get(self.stage, 1e9)
            self.state["best_val_loss"][self.stage] = min(bv, logs["val_loss"])
        self.model.save(self.last_path)
        save_json(self.state, self.state_path)


def train_model(name, cfg, mdir: Path, train_ds, val_ds, cweights, n_classes, size):
    """Trains (or resumes) one architecture. Returns the final state dict."""
    mdir = Path(mdir)
    mdir.mkdir(parents=True, exist_ok=True)
    state_path = mdir / "train_state.json"
    state = load_json(state_path) or {"name": name, "done": [], "epochs_done": {}, "history": {},
                                      "best_val_loss": {}, "seconds": 0.0}
    t0 = time.time()
    stages = stages_for(name, cfg["train"])
    for si, st in enumerate(stages):
        s = st["name"]
        if s in state["done"]:
            log(f"[{name}] stage '{s}' already complete - skipping")
            continue
        last, best = mdir / f"last_{s}.keras", mdir / f"best_{s}.keras"
        if last.exists():
            model = M.load_model(last)
            initial = state["epochs_done"].get(s, 0)
            log(f"[{name}] resuming stage '{s}' from epoch {initial}")
        else:
            if si == 0:
                model = M.build_model(name, n_classes, size, cfg["train"]["pretrained"])
            else:
                model = M.load_model(mdir / f"best_{stages[si - 1]['name']}.keras")
            initial = 0
        M.set_trainable(model, st["mode"], st.get("unfreeze_last", 40))
        M.compile_model(model, st["lr"])
        cbs = [
            keras.callbacks.ModelCheckpoint(str(best), monitor="val_loss", save_best_only=True,
                                            initial_value_threshold=state["best_val_loss"].get(s)),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=st["patience"], restore_best_weights=False),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(2, st["patience"] // 3),
                                              min_lr=1e-7),
            SaveState(state_path, state, s, last),
        ]
        if initial < st["epochs"]:
            model.fit(train_ds, validation_data=val_ds, epochs=st["epochs"], initial_epoch=initial,
                      class_weight=cweights, callbacks=cbs, verbose=2)
        if not best.exists():           # e.g. zero epochs executed
            model.save(best)
        state["done"].append(s)
        state["seconds"] += time.time() - t0
        t0 = time.time()
        save_json(state, state_path)
        log(f"[{name}] stage '{s}' complete")
    final = mdir / "final.keras"
    model = M.load_model(mdir / f"best_{stages[-1]['name']}.keras")
    model.save(final)
    reloaded = M.load_model(final)
    probe = np.random.default_rng(0).integers(0, 255, size=(4, size, size, 3)).astype("float32")
    state["reload_max_abs_diff"] = float(np.abs(model.predict(probe, verbose=0) - reloaded.predict(probe, verbose=0)).max())
    state["output_shape"] = list(reloaded.output_shape)
    state["final_checkpoint"] = str(final)
    state["complete"] = True
    save_json(state, state_path)
    return state


def merged_history(state):
    """Concatenate stage histories into one curve set (+ stage boundaries)."""
    out, bounds, n = {}, [], 0
    for s, h in state["history"].items():
        length = len(next(iter(h.values()))) if h else 0
        for k, v in h.items():
            out.setdefault(k, []).extend(v)
        n += length
        bounds.append((s, n))
    return out, bounds
