"""Train movement classifiers and compare them with the rule-based detector.

Models compared:
    Logistic regression, SVM (RBF kernel), random forest and k-nearest
    neighbours from scikit-learn, plus a small TensorFlow neural network
    (skipped if TensorFlow is not installed).

Evaluation:
    Session-grouped cross-validation. Every fold holds out whole recording
    sessions, so a model is always scored on a session it never saw. Frames
    within one session are nearly identical to their neighbours; splitting
    frames at random would leak near-duplicates into the test set and
    inflate the scores.

    The rule-based detector is scored on the same frames, using the
    prediction stored at recording time.

Augmentation:
    Each model is also trained with mirrored and jittered copies of the
    training folds (see ai/augment.py) and reported as a separate row. Test
    folds are never augmented, so every score is on real, unseen recordings.

Selection:
    The model with the best macro F1 (the mean of per-class F1, so every
    action counts equally) among those fast enough for real time: under
    5 ms per frame, a small slice of the ~33 ms available at 30 fps.

Usage:
    python -m tools.train_classifiers
    python -m tools.train_classifiers --no-tensorflow

Outputs:
    models/movement_classifier.joblib   the selected model, used by the game
    reports/model_comparison.md         metrics table and the reasons for the choice
    reports/metrics.json                the same numbers, machine-readable
    reports/confusion_*.png             confusion matrices
"""

import argparse
import glob
import json
import os
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ai.augment import augment
from ai.keras_mlp import KerasMLPClassifier, tensorflow_available
from ai.pose_features import feature_names
from tools.record_training_data import ACTIONS, OUTPUT_DIR

LATENCY_BUDGET_MS = 5.0
MIN_SESSIONS = 3

WHY = {
    "Logistic regression": "a linear model: fast and easy to interpret, but it can only separate actions with straight boundaries in feature space.",
    "SVM (RBF)": "learns curved boundaries between actions and works well on small, scaled feature sets like this one.",
    "Random forest": "an ensemble of decision trees that handles non-linear patterns without feature scaling and is robust to noisy features.",
    "k-nearest neighbours": "classifies a frame by the most similar recorded frames; simple, but sensitive to scaling and slower as the data grows.",
    "Neural network (TensorFlow)": "a two-layer network that can learn feature interactions itself, at the cost of more data and tuning.",
}


def why(name):
    base = name.replace(AUGMENTED_SUFFIX, "")
    text = WHY.get(base, "")
    if name.endswith(AUGMENTED_SUFFIX):
        text += " It was trained with mirrored and jittered copies of the training data."
    return text


def build_models(include_tensorflow=True, random_state=42):
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        # Calibration turns SVM scores into probabilities for the game's confidence threshold.
        "SVM (RBF)": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(kernel="rbf", C=3.0),
                                                                            ensemble=False)),
        "Random forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=1,
                                                random_state=random_state),
        "k-nearest neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    }
    if include_tensorflow and tensorflow_available():
        models["Neural network (TensorFlow)"] = KerasMLPClassifier(random_state=random_state)
    return models


def load_sessions(data_dir=OUTPUT_DIR):
    files = sorted(glob.glob(os.path.join(data_dir, "session_*.csv")))
    frames = [pd.read_csv(path, dtype={"session_id": str}) for path in files]
    frames = [df for df in frames if not df.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


AUGMENTED_SUFFIX = " + augmentation"


def grouped_cv_predict(model, X, y, groups, cv, names=None, use_augmentation=False):
    """Out-of-fold predictions; training folds are optionally augmented, test folds never are."""
    predictions = np.empty(len(y), dtype=object)
    for train_idx, test_idx in cv.split(X, y, groups):
        X_train, y_train = X[train_idx], y[train_idx]
        if use_augmentation:
            X_train, y_train = augment(X_train, y_train, names)
        fitted = clone(model).fit(X_train, y_train)
        predictions[test_idx] = fitted.predict(X[test_idx])
    return predictions


def measure_latency_ms(model, X, repeats=200):
    row = X[:1]
    model.predict_proba(row)  # warm up
    start = time.perf_counter()
    for _ in range(repeats):
        model.predict_proba(row)
    return (time.perf_counter() - start) / repeats * 1000


def score(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=ACTIONS, average="macro", zero_division=0)),
        "per_class_f1": {
            label: float(value)
            for label, value in zip(
                ACTIONS, f1_score(y_true, y_pred, labels=ACTIONS, average=None, zero_division=0)
            )
        },
    }


def select_model(results):
    """Best macro F1 among models within the latency budget (all models if none are)."""
    fast = {name: r for name, r in results.items() if r["latency_ms"] <= LATENCY_BUDGET_MS}
    pool = fast or results
    return max(pool, key=lambda name: (pool[name]["macro_f1"], -pool[name]["latency_ms"]))


def save_confusion_png(y_true, y_pred, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = confusion_matrix(y_true, y_pred, labels=ACTIONS, normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(ACTIONS)), [a.replace("_save", "") for a in ACTIONS])
    ax.set_yticks(range(len(ACTIONS)), [a.replace("_save", "") for a in ACTIONS])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(len(ACTIONS)):
        for j in range(len(ACTIONS)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    color="white" if matrix[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def slug(name):
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")


def write_report(path, dataset, baseline, results, best):
    lines = ["# Movement classifier comparison", ""]
    lines += [
        f"Generated {datetime.now():%Y-%m-%d %H:%M}.",
        "",
        "## Data",
        "",
        f"- {dataset['frames']:,} labelled frames from {dataset['sessions']} recording sessions",
        "- Frames per action: " + ", ".join(f"{k} {v:,}" for k, v in dataset["per_class"].items()),
        f"- Evaluation: {dataset['folds']}-fold cross-validation grouped by session "
        "(each fold is scored on sessions the model never saw)",
        "- Rows marked \"+ augmentation\" were trained with mirrored and jittered copies of the training folds; "
        "test folds are always unmodified real recordings",
        "",
        "## Results",
        "",
        "| Detector | Accuracy | Macro F1 | " + " | ".join(a.replace("_save", "") + " F1" for a in ACTIONS)
        + " | Latency (ms/frame) |",
        "|---|---|---|" + "---|" * len(ACTIONS) + "---|",
    ]

    def row(name, r, latency):
        per_class = " | ".join(f"{r['per_class_f1'][a]:.2f}" for a in ACTIONS)
        marker = " **(selected)**" if name == best else ""
        return f"| {name}{marker} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {per_class} | {latency} |"

    lines.append(row("Rule-based baseline", baseline, "<0.01"))
    for name, r in sorted(results.items(), key=lambda item: -item[1]["macro_f1"]):
        lines.append(row(name, r, f"{r['latency_ms']:.2f}"))

    b = results[best]
    gain = b["macro_f1"] - baseline["macro_f1"]
    runner_up = sorted((n for n in results if n != best), key=lambda n: -results[n]["macro_f1"])
    lines += ["", "## Why this model", ""]
    lines.append(
        f"**{best}** had the highest macro F1 ({b['macro_f1']:.3f}) among models that run within "
        f"{LATENCY_BUDGET_MS:.0f} ms per frame ({b['latency_ms']:.2f} ms measured). It is {why(best)}"
    )
    if runner_up:
        r = runner_up[0]
        lines.append(
            f"\nThe next best was {r} at {results[r]['macro_f1']:.3f} macro F1 and "
            f"{results[r]['latency_ms']:.2f} ms per frame."
        )
    if gain > 0.005:
        verdict = f"improves on it by {gain:.3f}"
    elif gain < -0.005:
        verdict = f"trails it by {-gain:.3f}, so the rules remain the stronger detector on this data"
    else:
        verdict = "matches it"
    lines.append(
        f"\nAgainst the rule-based detector ({baseline['macro_f1']:.3f} macro F1 on the same frames), "
        f"the selected model {verdict}."
    )
    weakest = min(ACTIONS, key=lambda a: b["per_class_f1"][a])
    lines.append(
        f"\nIts weakest action is `{weakest}` (F1 {b['per_class_f1'][weakest]:.2f}); "
        f"see the confusion matrix for which actions it is confused with."
    )
    gains = [
        results[name + AUGMENTED_SUFFIX]["macro_f1"] - results[name]["macro_f1"]
        for name in results
        if not name.endswith(AUGMENTED_SUFFIX) and name + AUGMENTED_SUFFIX in results
    ]
    if gains:
        lines += ["", "## Effect of augmentation", ""]
        lines.append(
            f"Across {len(gains)} models, augmentation changed macro F1 on unseen sessions by "
            f"{np.mean(gains):+.3f} on average (from {min(gains):+.3f} to {max(gains):+.3f})."
        )

    lines += [
        "",
        "## Confusion matrices",
        "",
        f"![{best}](confusion_{slug(best)}.png)",
        "",
        "![Rule-based baseline](confusion_rule_based_baseline.png)",
        "",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and compare movement classifiers.")
    parser.add_argument("--data-dir", default=OUTPUT_DIR)
    parser.add_argument("--model-out", default=os.path.join("models", "movement_classifier.joblib"))
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--no-tensorflow", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true", help="Skip the augmented variants.")
    args = parser.parse_args(argv)

    df = load_sessions(args.data_dir)
    if df.empty:
        print(f"No sessions found in {args.data_dir}. Record some with: python -m tools.record_training_data")
        return None

    sessions = df["session_id"].nunique()
    if sessions < MIN_SESSIONS:
        print(f"Found {sessions} session(s); record at least {MIN_SESSIONS} for a fair evaluation.")
        return None

    names = feature_names()
    X = df[names].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    groups = df["session_id"].to_numpy()
    folds = min(5, sessions)
    cv = GroupKFold(n_splits=folds)

    dataset = {
        "frames": len(df),
        "sessions": sessions,
        "folds": folds,
        "per_class": {a: int((y == a).sum()) for a in ACTIONS},
    }
    print(f"{dataset['frames']} frames, {sessions} sessions, {folds}-fold grouped cross-validation")

    baseline = score(y, df["rule_action"].to_numpy())
    print(f"  Rule-based baseline: accuracy {baseline['accuracy']:.3f}, macro F1 {baseline['macro_f1']:.3f}")

    results, fitted, predictions = {}, {}, {}
    variants = [False] if args.no_augmentation else [False, True]
    for base_name, model in build_models(include_tensorflow=not args.no_tensorflow).items():
        for use_augmentation in variants:
            name = base_name + (AUGMENTED_SUFFIX if use_augmentation else "")
            pred = grouped_cv_predict(model, X, y, groups, cv, names, use_augmentation)
            X_fit, y_fit = augment(X, y, names) if use_augmentation else (X, y)
            final = clone(model).fit(X_fit, y_fit)
            result = score(y, pred)
            result["latency_ms"] = measure_latency_ms(final, X)
            result["augmented"] = use_augmentation
            results[name], fitted[name], predictions[name] = result, final, pred
            print(f"  {name}: accuracy {result['accuracy']:.3f}, macro F1 {result['macro_f1']:.3f}, "
                  f"{result['latency_ms']:.2f} ms/frame")

    best = select_model(results)
    print(f"Selected: {best}")

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)
    joblib.dump(
        {
            "model": fitted[best],
            "model_name": best,
            "feature_names": names,
            "classes": list(fitted[best].classes_),
            "metrics": results[best],
            "baseline": baseline,
            "dataset": dataset,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
        },
        args.model_out,
        compress=3,
    )

    os.makedirs(args.reports_dir, exist_ok=True)
    save_confusion_png(y, predictions[best], best, os.path.join(args.reports_dir, f"confusion_{slug(best)}.png"))
    save_confusion_png(y, df["rule_action"].to_numpy(), "Rule-based baseline",
                       os.path.join(args.reports_dir, "confusion_rule_based_baseline.png"))
    write_report(os.path.join(args.reports_dir, "model_comparison.md"), dataset, baseline, results, best)
    with open(os.path.join(args.reports_dir, "metrics.json"), "w") as f:
        json.dump({"dataset": dataset, "baseline": baseline, "models": results, "selected": best}, f, indent=2)

    print(classification_report(y, predictions[best], labels=ACTIONS, zero_division=0))
    print(f"Model saved to {args.model_out}; report in {args.reports_dir}/model_comparison.md")
    return {"best": best, "results": results, "baseline": baseline}


if __name__ == "__main__":
    main()
