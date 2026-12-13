#!/usr/bin/env python3
"""
Stage 2: train, compare and export a multi-class clinical diagnosis model.

    python train_model.py                       # uses data/clinical_cases.csv
    python train_model.py --data my.csv --cv 5 --out clinical_triage_model.pkl

Steps
  1. load + validate the CSV (schema, ranges, duplicates, class distribution)
  2. preprocessing inside a ColumnTransformer (fit on training folds only -> no leakage)
       numeric     : median impute (+ missing indicator) -> StandardScaler
       categorical : most-frequent impute -> OneHotEncoder(handle_unknown="ignore")
       binary flags: impute missing as 0 ("not documented" = not present)
  3. compare RandomForest, HistGradientBoosting (sklearn gradient boosting) and a
     multinomial LogisticRegression baseline with stratified k-fold CV
  4. pick the best model on macro recall (missing a diagnosis is the costly error),
     refit on the training split and evaluate once on the held-out test split:
     macro/weighted precision, recall, F1, top-3 accuracy, confusion matrix and the
     most-confused condition pairs with the features they share
  5. export the fitted Pipeline + metadata to clinical_triage_model.pkl (joblib)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, log_loss, make_scorer, classification_report, confusion_matrix,
                             precision_recall_fscore_support, top_k_accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from monitoring import reference_profile
from generate_dataset import (BINARY_FEATURES, CATEGORICAL_FEATURES, CONDITIONS,
                              NUMERIC_FEATURES, TARGET)

MODEL_VERSION = "0.2.0"
RANGES = {  # plausible physiological bounds used for validation
    "age_years": (0, 110), "temperature_c": (33, 43), "pulse_rate": (30, 220),
    "respiratory_rate": (5, 90), "sbp": (50, 250), "dbp": (25, 150), "bmi": (8, 60),
    "o2_sat": (50, 100), "symptom_duration_weeks": (0, 520), "muac_cm": (6, 35),
    "dysphagia_grade": (0, 6),
}


# ------------------------------------------------------------------ 1. load & validate
def load_and_validate(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"\n=== Data validation: {path} ===")
    print(f"rows={len(df):,}  columns={df.shape[1]}")

    expected = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES + [TARGET]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    n_dup = df.drop(columns=["case_id"], errors="ignore").duplicated().sum()
    print(f"duplicate rows: {n_dup}")
    if df[TARGET].isna().any():
        raise ValueError("Target column has missing labels")

    for col, (lo, hi) in RANGES.items():
        bad = df[col].notna() & ~df[col].between(lo, hi)
        if bad.any():
            print(f"  WARNING {col}: {bad.sum()} values outside [{lo}, {hi}] -> set to NaN")
            df.loc[bad, col] = np.nan
    for col in BINARY_FEATURES:
        bad = df[col].notna() & ~df[col].isin([0, 1])
        if bad.any():
            raise ValueError(f"{col} must be 0/1, found {df.loc[bad, col].unique()[:5]}")

    df[BINARY_FEATURES] = df[BINARY_FEATURES].astype(float)  # consistent dtype for fit/predict
    miss = df[expected].isna().mean()
    miss = miss[miss > 0].sort_values(ascending=False)
    print("missingness (non-zero):", ", ".join(f"{k}={v:.1%}" for k, v in miss.items()))

    counts = df[TARGET].value_counts()
    print(f"\nclasses={len(counts)}  min={counts.min()} ({counts.idxmin()})  "
          f"max={counts.max()} ({counts.idxmax()})  imbalance ratio={counts.max() / counts.min():.2f}")
    if counts.min() < 10:
        raise ValueError("Some classes have <10 samples; stratified CV is unreliable")
    return df


# ------------------------------------------------------------------ 2. preprocessing
def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    binary = SimpleImputer(strategy="constant", fill_value=0)
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
        ("bin", binary, BINARY_FEATURES),
    ], remainder="drop", verbose_feature_names_out=False)


def candidate_models(seed: int) -> dict:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0,
            class_weight="balanced", early_stopping=True, validation_fraction=0.1,
            random_state=seed),
        "logistic_regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
    }


def make_pipeline(model) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])


# ------------------------------------------------------------------ 3. compare
def compare_models(X, y, cv: int, seed: int) -> pd.DataFrame:
    print(f"\n=== {cv}-fold stratified CV on training split ===")
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    scoring = {"recall_macro": "recall_macro", "precision_macro": "precision_macro",
               "f1_macro": "f1_macro", "f1_weighted": "f1_weighted",
               "top3": make_scorer(top_k_accuracy_score, k=3, response_method="predict_proba")}
    rows = []
    for name, model in candidate_models(seed).items():
        t0 = time.time()
        res = cross_validate(make_pipeline(model), X, y, cv=skf, scoring=scoring, n_jobs=1)
        row = {"model": name, **{k: res[f"test_{k}"].mean() for k in scoring},
               "recall_macro_sd": res["test_recall_macro"].std(), "seconds": time.time() - t0}
        rows.append(row)
        print(f"  {name:<24} recall_macro={row['recall_macro']:.3f}±{row['recall_macro_sd']:.3f} "
              f"f1_macro={row['f1_macro']:.3f} top3={row['top3']:.3f} ({row['seconds']:.0f}s)")
    return pd.DataFrame(rows).sort_values(["recall_macro", "f1_macro"], ascending=False)


# ------------------------------------------------------------------ 3b. calibrate
def expected_calibration_error(y_true, proba, classes, n_bins: int = 10) -> float:
    """ECE of the top-1 prediction: |confidence - accuracy| averaged over confidence bins."""
    conf = proba.max(axis=1)
    correct = (np.asarray(classes)[proba.argmax(axis=1)] == np.asarray(y_true)).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(conf[bins == b].mean() - correct[bins == b].mean()) * (bins == b).mean()
                     for b in range(n_bins) if (bins == b).any()))


def multiclass_brier(y_true, proba, classes) -> float:
    onehot = (np.asarray(y_true)[:, None] == np.asarray(classes)[None, :]).astype(float)
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def prob_metrics(model, X, y) -> dict:
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    return {"log_loss": log_loss(y, proba, labels=classes),
            "brier": multiclass_brier(y, proba, classes),
            "ece": expected_calibration_error(y, proba, classes),
            "mean_top1_confidence": float(proba.max(axis=1).mean()),
            "top1_accuracy": float(accuracy_score(y, np.asarray(classes)[proba.argmax(axis=1)]))}


def build_model(name: str, seed: int, calibration: str):
    """Whole pipeline (preprocessing + model), optionally wrapped in CalibratedClassifierCV.
    Wrapping the full pipeline keeps calibration folds leak-free too."""
    pipe = make_pipeline(candidate_models(seed)[name])
    if calibration == "none":
        return pipe
    return CalibratedClassifierCV(pipe, method=calibration,
                                  cv=StratifiedKFold(3, shuffle=True, random_state=seed))


def choose_calibration(name: str, X, y, seed: int) -> tuple[str, pd.DataFrame]:
    """Pick none / sigmoid / isotonic by log loss on a validation split of the TRAINING data."""
    print("\n=== Probability calibration (validation split of training data) ===")
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    rows = []
    for method in ("none", "sigmoid", "isotonic"):
        m = build_model(name, seed, method).fit(X_fit, y_fit)
        r = {"calibration": method, **prob_metrics(m, X_val, y_val)}
        rows.append(r)
        print(f"  {method:<9} log_loss={r['log_loss']:.3f} brier={r['brier']:.3f} ece={r['ece']:.3f} "
              f"mean_conf={r['mean_top1_confidence']:.3f} acc={r['top1_accuracy']:.3f}")
    table = pd.DataFrame(rows).sort_values("log_loss")
    return table.iloc[0]["calibration"], table


# ------------------------------------------------------------------ 4. evaluate
def shared_features(df: pd.DataFrame, a: str, b: str, k: int = 5) -> list[str]:
    """Binary features common (>=50%) in both classes - why the pair is confusable."""
    prev = df.groupby(TARGET)[BINARY_FEATURES].mean()
    both = prev.loc[[a, b]].min()
    return [f for f in both.sort_values(ascending=False).index[:k] if both[f] >= 0.5]


def evaluate(pipe: Pipeline, X_test, y_test, df_train: pd.DataFrame, out_dir: Path) -> dict:
    classes = list(pipe.classes_)
    y_pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)

    p_m, r_m, f_m, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": p_m, "recall_macro": r_m, "f1_macro": f_m,
        "precision_weighted": p_w, "recall_weighted": r_w, "f1_weighted": f_w,
        "top3_accuracy": top_k_accuracy_score(y_test, proba, k=3, labels=classes),
    }
    print("\n=== Held-out test set ===")
    for k, v in metrics.items():
        print(f"  {k:<20} {v:.3f}")

    report = classification_report(y_test, y_pred, digits=3, zero_division=0)
    print("\n" + report)

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    cm_df = pd.DataFrame(cm, index=[f"true:{c}" for c in classes], columns=[f"pred:{c}" for c in classes])
    cm_df.to_csv(out_dir / "confusion_matrix.csv")

    # most-confused pairs (row-normalised = share of the true class sent to the wrong class)
    support = cm.sum(axis=1, keepdims=True)
    rates = cm / np.maximum(support, 1)
    pairs = []
    for i, a in enumerate(classes):
        for j, b in enumerate(classes):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": a, "predicted_as": b, "count": int(cm[i, j]),
                              "rate": float(rates[i, j]),
                              "shared_features": shared_features(df_train, a, b)})
    pairs.sort(key=lambda d: (-d["count"], -d["rate"]))
    print("=== Most-confused condition pairs (true -> predicted) ===")
    for p in pairs[:10]:
        print(f"  {p['true']:<38} -> {p['predicted_as']:<38} n={p['count']:<3} ({p['rate']:.0%})  "
              f"shared: {', '.join(p['shared_features']) or '-'}")

    _plot_confusion(cm, classes, out_dir / "confusion_matrix.png")
    (out_dir / "classification_report.txt").write_text(report)
    return {"metrics": metrics, "confused_pairs": pairs[:15]}


def _plot_confusion(cm, classes, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed - skipping confusion_matrix.png)")
        return
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised recall) - held-out test set")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def feature_importance(pipe: Pipeline, top: int = 20) -> list[tuple[str, float]]:
    model = pipe.named_steps["model"]
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_).mean(axis=0)
    else:
        return []
    order = np.argsort(imp)[::-1][:top]
    return [(str(names[i]), float(imp[i])) for i in order]


# ------------------------------------------------------------------ model card
def write_model_card(model_path: Path, bundle: dict, results: dict, calibration: str) -> Path:
    """Sidecar JSON describing the artefact; the service refuses a .pkl whose hash differs."""
    card = {
        "model_file": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "model_version": bundle["model_version"],
        "model_name": bundle["model_name"],
        "calibration": calibration,
        "trained_at": bundle["trained_at"],
        "training_data": bundle["trained_on"],
        "training_data_sha256": bundle["data_sha256"],
        "n_rows": bundle["n_train_rows"],
        "classes": bundle["classes"],
        "test_metrics": results["metrics"],
        "runtime": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "intended_use": "Clinical decision support for clinicians: ranked differential diagnoses from a structured "
                        "history and examination. Not for use by patients, not a substitute for clinical judgement.",
        "limitations": ["Trained on synthetic data derived from teaching material; not validated on real patients.",
                        "Covers only the listed conditions; anything else is forced into the nearest class."],
        "disclaimer": bundle["disclaimer"],
    }
    path = model_path.with_suffix(".card.json")
    path.write_text(json.dumps(card, indent=2, default=float))
    return path


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/clinical_cases.csv")
    ap.add_argument("--out", default="clinical_triage_model.pkl")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--cv", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calibration", choices=["auto", "none", "sigmoid", "isotonic"], default="auto",
                    help="probability calibration; auto picks by validation log loss")
    args = ap.parse_args()

    out_dir = Path(args.reports)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_validate(Path(args.data))
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
    X, y = df[features], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed)
    print(f"\ntrain={len(X_train):,}  test={len(X_test):,} (stratified, test set untouched until final evaluation)")

    comparison = compare_models(X_train, y_train, args.cv, args.seed)
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    print(f"\nBest model by CV macro recall: {best_name}")

    if args.calibration == "auto":
        calibration, calib_table = choose_calibration(best_name, X_train, y_train, args.seed)
        calib_table.to_csv(out_dir / "calibration_comparison.csv", index=False)
    else:
        calibration = args.calibration
    print(f"\nCalibration: {calibration}")

    uncalibrated = make_pipeline(candidate_models(args.seed)[best_name]).fit(X_train, y_train)
    best = build_model(best_name, args.seed, calibration).fit(X_train, y_train)
    results = evaluate(best, X_test, y_test, df.loc[X_train.index], out_dir)
    results["probability_quality_test"] = {"uncalibrated": prob_metrics(uncalibrated, X_test, y_test)}
    if calibration != "none":
        results["probability_quality_test"][calibration] = prob_metrics(best, X_test, y_test)
    print("=== Probability quality on test set ===")
    for k, v in results["probability_quality_test"].items():
        print(f"  {k:<12} log_loss={v['log_loss']:.3f} brier={v['brier']:.3f} ece={v['ece']:.3f} "
              f"mean_conf={v['mean_top1_confidence']:.3f}")

    importances = feature_importance(uncalibrated)
    if importances:
        print("=== Top features ===")
        for n, v in importances[:15]:
            print(f"  {n:<32} {v:.4f}")

    # Refit on all data for the exported artefact (settings fixed above)
    final = build_model(best_name, args.seed, calibration).fit(X, y)
    bundle = {
        "pipeline": final,
        "model_name": best_name,
        "calibration": calibration,
        "model_version": MODEL_VERSION,
        "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES,
                     "binary": BINARY_FEATURES},
        "classes": list(final.classes_),
        "condition_info": {k: {"specialty": v["specialty"], "pathway": v["pathway"]}
                           for k, v in CONDITIONS.items()},
        "test_metrics": results["metrics"],
        "trained_on": str(args.data),
        "n_train_rows": int(len(df)),
        "disclaimer": "Trained on SYNTHETIC data. Decision-support prototype only; not a medical device.",
        "reference_profile": reference_profile(X, NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES),
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, args.out, compress=3)
    write_model_card(Path(args.out), bundle, results, calibration)
    summary = {"best_model": best_name, "cv_comparison": comparison.to_dict(orient="records"),
               **results, "top_features": importances}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    size = Path(args.out).stat().st_size / 1e6
    print(f"\nSaved {args.out} ({size:.1f} MB) and reports in {out_dir}/")


if __name__ == "__main__":
    main()
