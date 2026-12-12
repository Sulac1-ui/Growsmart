"""Train and benchmark KNN, RandomForest, XGBoost, and LightGBM on Crop_classification.csv.

Selects the best model by 5-fold stratified CV Macro-F1 (tie-break: Accuracy, then latency)
and saves it to saved_model/best_crop_model.joblib along with saved_model/crop_benchmark.json.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_NAMES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def build_models(random_state: int = 42) -> dict[str, object]:
    return {
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance")),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            num_leaves=15,
            learning_rate=0.1,
            min_child_samples=15,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def measure_inference_ms(model: object, sample: pd.DataFrame, warmup: int = 20, runs: int = 200) -> float:
    for _ in range(warmup):
        model.predict(sample)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.predict(sample)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark crop recommendation models.")
    parser.add_argument("--data", type=Path, default=BASE_DIR / "Crop_classification.csv")
    parser.add_argument("--out-dir", type=Path, default=BASE_DIR / "saved_model")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    X = df[FEATURE_NAMES].copy()
    le = LabelEncoder()
    y = le.fit_transform(df["label"])

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    models = build_models(random_state=args.seed)

    results: list[dict] = []
    fitted_models: dict[str, object] = {}
    sample = X.iloc[[0]]

    for name, template_model in models.items():
        fold_accs = []
        fold_f1s = []
        for train_idx, val_idx in skf.split(X, y):
            m = build_models(random_state=args.seed)[name]
            m.fit(X.iloc[train_idx], y[train_idx])
            preds = m.predict(X.iloc[val_idx])
            fold_accs.append(accuracy_score(y[val_idx], preds))
            fold_f1s.append(f1_score(y[val_idx], preds, average="macro"))

        # Fit final model on full dataset and benchmark fit time, latency, and size
        final_model = build_models(random_state=args.seed)[name]
        t0 = time.perf_counter()
        final_model.fit(X, y)
        fit_time_s = time.perf_counter() - t0

        latency_ms = measure_inference_ms(final_model, sample)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            joblib.dump(final_model, tmp_path, compress=3)
            size_kb = os.path.getsize(tmp_path) / 1024.0
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        fitted_models[name] = final_model
        results.append(
            {
                "model": name,
                "cv_accuracy_mean": round(float(np.mean(fold_accs)), 6),
                "cv_accuracy_std": round(float(np.std(fold_accs)), 6),
                "cv_macro_f1_mean": round(float(np.mean(fold_f1s)), 6),
                "cv_macro_f1_std": round(float(np.std(fold_f1s)), 6),
                "fit_time_s": round(fit_time_s, 4),
                "inference_ms": round(latency_ms, 4),
                "size_kb": round(size_kb, 2),
            }
        )

    # Select winner: highest Macro-F1, then highest Accuracy, then fastest inference
    results.sort(
        key=lambda r: (-r["cv_macro_f1_mean"], -r["cv_accuracy_mean"], r["inference_ms"])
    )
    winner = results[0]
    winner_name = winner["model"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": winner_name,
        "model": fitted_models[winner_name],
        "label_encoder": le,
        "feature_names": FEATURE_NAMES,
        "cv_accuracy_mean": winner["cv_accuracy_mean"],
        "cv_macro_f1_mean": winner["cv_macro_f1_mean"],
    }
    best_model_path = args.out_dir / "best_crop_model.joblib"
    joblib.dump(bundle, best_model_path, compress=3)

    report = {
        "dataset": str(args.data.name),
        "rows": int(len(df)),
        "features": FEATURE_NAMES,
        "num_classes": int(len(le.classes_)),
        "folds": args.folds,
        "winner": winner_name,
        "saved_model_path": str(best_model_path.relative_to(BASE_DIR)),
        "results": results,
    }
    report_path = args.out_dir / "crop_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2))

    print("\n=== Crop Recommendation 5-Fold CV Benchmark ===")
    header = f"{'Model':<14} {'CV Acc':>10} {'CV F1':>10} {'Fit (s)':>9} {'Infer (ms)':>11} {'Size (KB)':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['model']:<14} "
            f"{r['cv_accuracy_mean']*100:>9.2f}% "
            f"{r['cv_macro_f1_mean']*100:>9.2f}% "
            f"{r['fit_time_s']:>9.3f} "
            f"{r['inference_ms']:>11.3f} "
            f"{r['size_kb']:>10.1f}"
        )
    print(f"\nWinner: {winner_name} -> saved to {best_model_path}")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
