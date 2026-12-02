"""Train a small snoring reader on the same sound measurements the phone's morning reading already makes.

Uses the cached lab measurements from modal_home_check.py (one row per 30 s) and the lab snore labels in the
PSG-Audio blocks. Trains on everyone except the 40 validation people, scores those 40, then exports the weights.

    modal run modal_snore.py
Prints JSON: validation scores and the weights (MorningModel.context, then the raw row, then its 5.5-minute average).
"""
import json
import modal
from modal_ears import image, volume

app = modal.App("sleep-snore", image=image.add_local_python_source("modal_ears", "modal_distill", "home_night_train"))
ROOT, FEATURES = "/vol/root", "/vol/root/runs/home-check-v3/features"


@app.function(volumes={"/vol": volume}, cpu=8, memory=32768, timeout=3600)
def train():
    from pathlib import Path
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from home_night_train import context, roll

    def rows(x):  # night-scaled context plus the raw above-floor levels, so a quiet night stays quiet
        return np.hstack([context(x, np.zeros(len(x)), False), x, roll(x, 5, np.mean)])
    from modal_distill import blocks_and_split

    blocks, validation = blocks_and_split()
    snore_at = blocks[0]["eventNames"].index("snore")
    labels = {}
    for path in sorted(Path(f"{ROOT}/data/blocks").glob("*.npz")):
        with np.load(path, allow_pickle=False) as b:
            name = path.name.split("[")[0]
            labels.setdefault(name, []).append((b["events"][:, snore_at] > 0).astype(np.int64))

    xs = {"train": [], "val": []}; ys = {"train": [], "val": []}; skipped = 0
    for path in sorted(Path(FEATURES).glob("*.npz")):
        d = np.load(path)
        snore = np.concatenate(labels.get(path.stem, [np.zeros(0, np.int64)]))
        if len(snore) != len(d["y"]):
            skipped += 1; continue
        keep = d["y"] >= 0
        group = "val" if path.stem.split("-")[0] in validation else "train"
        xs[group].append(rows(d["x"])[keep]); ys[group].append(snore[keep])
    xt, yt = np.concatenate(xs["train"]), np.concatenate(ys["train"])
    xv, yv = np.concatenate(xs["val"]), np.concatenate(ys["val"])

    out = {"rows": {"train": len(yt), "validation": len(yv)}, "skippedRecordings": skipped,
           "snoreShare": {"train": round(float(yt.mean()), 4), "validation": round(float(yv.mean()), 4)}, "runs": {}}
    best = None
    for c in (0.003, 0.01, 0.03, 0.1):
        m = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(xt, yt)
        p = m.predict_proba(xv)[:, 1]
        auc = float(roc_auc_score(yv, p))
        out["runs"][str(c)] = {"auc": round(auc, 4), "averagePrecision": round(float(average_precision_score(yv, p)), 4)}
        if best is None or auc > best[0]:
            best = (auc, c, m)
    _, c, m = best
    out["chosenC"] = c
    out["weights"] = {"coefficients": m.coef_[0].round(8).tolist(), "intercept": round(float(m.intercept_[0]), 8)}
    return json.dumps(out)


@app.local_entrypoint()
def main():
    print(train.remote())
