"""Grouped evaluation of the training recipe on a rebuilt dataset, without
legacy features.

``models.retrain`` gates promotion on a paired comparison that needs the old
feature rows (``legacy_features_json``). Records extracted only by the new
reader have none, so retrain cannot say anything about them. This report can:

- the candidate recipe (the LightGBM ``retrain`` trains) in grouped
  out-of-fold CV, no event split across train and test;
- what the same folds give the majority class (always PETIR) and the
  incumbent's estimator refitted on the new features: the honest baselines;
- calibration: confidence against accuracy, ECE, and a temperature fitted
  cross-fold, so the number shipped in ``CALIBRATION_TEMPERATURE`` comes with
  its evidence;
- the frozen incumbent on records it never trained on, when its bundle lists
  its training records.

It trains nothing that is saved and promotes nothing.

    python -m models.evaluate_dataset --dataset data/features/labeled_features_v2.csv --out out/evaluation.json
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from models.feature_schema import FEATURE_COLS, build_feature_frame
from models.retrain import eligible_rows
from models.train import ALL_CLASSES, build_class_weight

CANDIDATE = LGBMClassifier(n_estimators=500, learning_rate=0.05, max_depth=6, num_leaves=31,
                           random_state=42, n_jobs=2, verbose=-1)


def _temperature(P: np.ndarray, T: float) -> np.ndarray:
    logits = np.log(np.clip(P, 1e-12, 1.0)) / T
    logits -= logits.max(1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


def _fit_temperature(P: np.ndarray, yi: np.ndarray) -> float:
    from scipy.optimize import minimize_scalar
    nll = lambda T: -np.mean(np.log(np.clip(_temperature(P, T)[np.arange(len(yi)), yi], 1e-12, 1.0)))
    return float(minimize_scalar(nll, bounds=(0.5, 50.0), method="bounded").x)


def _calibration(P: np.ndarray, y: np.ndarray) -> dict:
    conf = P.max(1)
    hit = np.array(ALL_CLASSES)[P.argmax(1)] == y
    bins = np.linspace(0, 1, 11)
    table, ece = [], 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            ece += abs(conf[m].mean() - hit[m].mean()) * m.sum()
            table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()),
                          "mean_conf": round(float(conf[m].mean()), 3), "accuracy": round(float(hit[m].mean()), 3)})
    return {"ece": round(ece / len(y), 3), "bins": table,
            "share_conf_ge_0.92": round(float((conf >= 0.92).mean()), 3)}


def _scores(y: np.ndarray, pred: np.ndarray) -> dict:
    report = classification_report(y, pred, labels=ALL_CLASSES, output_dict=True, zero_division=0)
    return {
        "accuracy": round(float((pred == y).mean()), 3),
        "f1_macro": round(float(f1_score(y, pred, labels=ALL_CLASSES, average="macro", zero_division=0)), 3),
        "recall": {c: round(report[c]["recall"], 2) for c in ALL_CLASSES},
        "precision": {c: round(report[c]["precision"], 2) for c in ALL_CLASSES},
    }


def evaluate(dataset: Path, incumbent_path: Path | None = None, n_splits: int = 5, seed: int = 42) -> dict:
    rows = eligible_rows(list(csv.DictReader(Path(dataset).open(encoding="utf-8-sig", newline=""))))
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["event_group"] for r in rows])
    groups_per_class = {c: len(set(groups[y == c])) for c in ALL_CLASSES}
    out = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "dataset": str(dataset), "rows": len(rows),
           "event_groups": len(set(groups)), "class_counts": {c: int((y == c).sum()) for c in ALL_CLASSES},
           "groups_per_class": groups_per_class,
           "note": "Classes with fewer event groups than folds are scored on few independent events."}
    usable = [c for c in ALL_CLASSES if groups_per_class[c] >= 2]
    splits = max(2, min(n_splits, min(groups_per_class[c] for c in usable)))
    folds = list(StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    if any(set(groups[a]) & set(groups[b]) for a, b in folds):
        raise ValueError("Event leakage in CV split")
    out["split"] = {"method": "StratifiedGroupKFold", "n_splits": splits, "random_state": seed}

    X = build_feature_frame(rows)
    incumbent = pickle.loads(Path(incumbent_path).read_bytes()) if incumbent_path and Path(incumbent_path).exists() else None
    estimators = {"candidate": CANDIDATE}
    if incumbent is not None:
        estimators["incumbent_refit"] = incumbent["clf"]

    for name, estimator in estimators.items():
        oof = np.empty(len(y), dtype=object)
        P = np.zeros((len(y), len(ALL_CLASSES)))
        for train, test in folds:
            weights = build_class_weight(pd.Series(y[train]), True, 0.80, 1.35)
            model = clone(estimator).set_params(class_weight=weights)
            if "n_jobs" in model.get_params():
                model.set_params(n_jobs=2)
            model.fit(X.iloc[train], y[train])
            oof[test] = model.predict(X.iloc[test])
            proba = model.predict_proba(X.iloc[test])
            for j, c in enumerate(model.classes_):
                P[test, ALL_CLASSES.index(c)] = proba[:, j]
        result = _scores(y, oof)
        result["confusion"] = confusion_matrix(y, oof, labels=ALL_CLASSES).tolist()
        result["calibration_raw"] = _calibration(P, y)
        yi = np.array([ALL_CLASSES.index(c) for c in y])
        crossfit, temps = np.zeros_like(P), []
        for train, test in folds:
            T = _fit_temperature(P[train], yi[train])
            temps.append(round(T, 2))
            crossfit[test] = _temperature(P[test], T)
        result["temperature_per_fold"] = temps
        result["calibration_temperature_crossfit"] = _calibration(crossfit, y)
        result["temperature_all"] = round(_fit_temperature(P, yi), 3)
        if name == "candidate":
            T = result["temperature_all"]
            Pt = _temperature(P, T)
            out["_predictions"] = [
                {"record_fingerprint": rows[i]["record_fingerprint"], "label": y[i], "predicted": str(oof[i]),
                 "confidence": round(float(Pt[i].max()), 3), "p_label": round(float(Pt[i, yi[i]]), 3)}
                for i in range(len(rows))
            ]
        out[name] = result

    out["always_petir"] = _scores(y, np.array(["PETIR"] * len(y)))

    trained_on = set(((incumbent or {}).get("training_profile") or {}).get("record_ids") or [])
    if incumbent is not None and trained_on:
        unseen = [i for i, r in enumerate(rows) if r["record_fingerprint"] not in trained_on]
        seen_groups = {r["event_group"] for r in rows if r["record_fingerprint"] in trained_on}
        unseen = [i for i in unseen if rows[i]["event_group"] not in seen_groups]
        if unseen:
            cols = incumbent.get("feature_cols") or FEATURE_COLS
            Xh = build_feature_frame([rows[i] for i in unseen], cols)
            pred = incumbent["clf"].predict(Xh)
            out["incumbent_frozen_on_unseen"] = {"rows": len(unseen), **_scores(y[unseen], pred)}
    else:
        out["incumbent_frozen_on_unseen"] = "Not available: the incumbent bundle does not list its training records"
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("data/features/labeled_features_v2.csv"))
    parser.add_argument("--incumbent", type=Path, default=Path("models/fault_classifier.pkl"))
    parser.add_argument("--out", type=Path, default=Path("out/evaluation.json"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--predictions", type=Path, help="write out-of-fold candidate predictions per record (CSV)")
    args = parser.parse_args(argv)
    result = evaluate(args.dataset, args.incumbent, args.folds)
    predictions = result.pop("_predictions", [])
    if args.predictions:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, ["record_fingerprint", "label", "predicted", "confidence", "p_label"])
            writer.writeheader()
            writer.writerows(predictions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    summary = {k: result[k] for k in ("rows", "event_groups", "groups_per_class")}
    for name in ("candidate", "incumbent_refit", "always_petir"):
        if isinstance(result.get(name), dict):
            summary[name] = {k: result[name][k] for k in ("accuracy", "f1_macro")}
    print(json.dumps(summary, indent=1), flush=True)
    return result


if __name__ == "__main__":
    main()
