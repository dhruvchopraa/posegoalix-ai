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

Data preparation:
    Sessions whose calibration failed (the player's torso size differs from
    calibration by more than DISTANCE_RANGE for most of the session) are
    excluded and listed in the report. Only frames from HOLD_START_SECONDS
    after each prompt are used: before that the player is still reacting, so
    those frames show a neutral stance whatever the label says.

Rule-based baseline:
    The rules' thresholds are tuned by grid search on the training sessions
    of each fold and scored on the held-out session, exactly like the models.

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
from ai import rules
from ai.pose_features import DISTANCE_RANGE, feature_names
from tools.record_training_data import ACTIONS, OUTPUT_DIR

LEGACY_ONSET_SECONDS = 0.35  # recordings made before prompt_t was stored started at this offset
HOLD_START_SECONDS = 1.0

LATENCY_BUDGET_MS = 5.0
MIN_SESSIONS = 3

WHY = {
    "Logistic regression": "a linear model: fast and easy to interpret, but it can only separate actions with straight boundaries in feature space.",
    "SVM (RBF)": "a kernel method that learns curved boundaries between actions and works well on small, scaled feature sets like this one.",
    "Random forest": "an ensemble of decision trees that handles non-linear patterns without feature scaling and is robust to noisy features.",
    "k-nearest neighbours": "a method that labels a frame by the most similar recorded frames; simple, but sensitive to scaling and slower as the data grows.",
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
                                                                            ensemble=False, cv=3)),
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


def grouped_cv_predict(model, X, y, groups, cv, names=None, use_augmentation=False, train_stride=1):
    """Out-of-fold predictions.

    Training folds are thinned to every ``train_stride``-th frame (neighbouring
    frames are near-duplicates) and optionally augmented. Test folds always
    keep every real frame, unmodified.
    """
    predictions = np.empty(len(y), dtype=object)
    for train_idx, test_idx in cv.split(X, y, groups):
        train_idx = train_idx[::train_stride]
        X_train, y_train = X[train_idx], y[train_idx]
        if use_augmentation:
            X_train, y_train = augment(X_train, y_train, names)
        fitted = clone(model).fit(X_train, y_train)
        predictions[test_idx] = fitted.predict(X[test_idx])
    return predictions


def add_prompt_time(df):
    """Seconds since the prompt appeared, for each frame."""
    if "prompt_t" in df.columns:
        return df
    df = df.sort_values(["session_id", "t"]).reset_index(drop=True)
    new_prompt = (
        (df["label"] != df["label"].shift())
        | (df["session_id"] != df["session_id"].shift())
        | (df["t"].diff() > 0.5)
    )
    block = new_prompt.cumsum()
    df["prompt_t"] = df["t"] - df.groupby(block)["t"].transform("min") + LEGACY_ONSET_SECONDS
    return df


def prepare(df, hold_start=HOLD_START_SECONDS):
    """Drop sessions with failed calibration and keep held-pose frames.

    Returns (prepared dataframe, list of (session_id, reason) exclusions).
    """
    df = add_prompt_time(df)
    excluded = []
    for session_id, ratio in df.groupby("session_id")["torso_ratio"].median().items():
        if not DISTANCE_RANGE[0] <= ratio <= DISTANCE_RANGE[1]:
            excluded.append((session_id, f"torso was {ratio:.2f}x its calibrated size; "
                                         "calibration happened at a different distance"))
    df = df[~df["session_id"].isin([s for s, _ in excluded])]
    df = df[df["prompt_t"] >= hold_start].reset_index(drop=True)
    return df, excluded


def tuned_rules_cv_predict(X, y, groups, cv, names):
    """Rule thresholds tuned on each training fold, applied to the held-out fold."""
    predictions = np.empty(len(y), dtype=object)

    def macro(y_true, y_pred):
        return f1_score(y_true, y_pred, labels=ACTIONS, average="macro", zero_division=0)

    for train_idx, test_idx in cv.split(X, y, groups):
        thresholds = rules.tune(X[train_idx], y[train_idx], names, macro)
        predictions[test_idx] = rules.classify(X[test_idx], names, thresholds)
    return predictions


def measure_latency_ms(model, X, repeats=200):
    row = X[:1]
    model.predict_proba(row)  # warm up
    start = time.perf_counter()
    for _ in range(repeats):
        model.predict_proba(row)
    return (time.perf_counter() - start) / repeats * 1000


def session_spread(y_true, y_pred, groups):
    """Lowest and highest macro F1 across held-out sessions."""
    values = [
        f1_score(y_true[groups == g], y_pred[groups == g], labels=ACTIONS, average="macro", zero_division=0)
        for g in np.unique(groups)
    ]
    return float(min(values)), float(max(values))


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


def write_report(path, dataset, baselines, results, best):
    baseline = baselines["Rules, tuned thresholds"]
    lines = ["# Movement classifier comparison", ""]
    lines += [
        f"Generated {datetime.now():%Y-%m-%d %H:%M}.",
        "",
        "## Data",
        "",
        f"- {dataset['frames']:,} labelled frames from {dataset['sessions']} recording sessions "
        f"({dataset.get('raw_frames', dataset['frames']):,} recorded in total)",
        f"- Frames from {dataset.get('hold_start', 0):.1f} s after each prompt, when the pose is held; earlier frames "
        "show the player still reacting and are not used for training or scoring",
        "- Frames per action: " + ", ".join(f"{k} {v:,}" for k, v in dataset["per_class"].items()),
        f"- Evaluation: {dataset['folds']}-fold cross-validation grouped by session "
        "(each fold is scored on sessions the model never saw)",
        f"- Training used every {dataset.get('train_stride', 1)} frame(s) of the training folds, since neighbouring "
        "frames at 30 fps are near-duplicates; scores are computed on every frame of the held-out sessions",
        "- Rule thresholds were tuned on the training sessions of each fold and scored on the held-out session, "
        "like the models",
        "- Rows marked \"+ augmentation\" were trained with mirrored and jittered copies of the training folds; "
        "test folds are always unmodified real recordings",
    ]
    for item in dataset.get("excluded", []):
        lines.append(f"- Excluded session {item['session_id']}: {item['reason']}")
    lines += [
        "",
        "## Results",
        "",
        "| Detector | Accuracy | Macro F1 | " + " | ".join(a.replace("_save", "") + " F1" for a in ACTIONS)
        + " | Macro F1 per session (min–max) | Latency (ms/frame) |",
        "|---|---|---|" + "---|" * len(ACTIONS) + "---|---|",
    ]

    def row(name, r, latency):
        per_class = " | ".join(f"{r['per_class_f1'][a]:.2f}" for a in ACTIONS)
        marker = " **(selected)**" if name == best else ""
        low, high = r.get("session_range", (r["macro_f1"], r["macro_f1"]))
        return (f"| {name}{marker} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {per_class} | "
                f"{low:.2f}–{high:.2f} | {latency} |")

    for name, r in baselines.items():
        lines.append(row(name, r, "<0.01"))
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
    close = [n for n in results if n != best and b["macro_f1"] - results[n]["macro_f1"] < 0.01]
    if close:
        lines.append(
            f"\n{', '.join(close)} scored within 0.01 macro F1 of it. With "
            f"{dataset['sessions']} sessions, differences that small are within session-to-session variation "
            "(see the per-session range), so these models perform about equally well on this data; the "
            "selection simply follows the stated rule of highest macro F1 within the latency budget."
        )
    if gain > 0.005:
        verdict = f"improves on it by {gain:.3f}"
    elif gain < -0.005:
        verdict = f"trails it by {-gain:.3f}, so the rules remain the stronger detector on this data"
    else:
        verdict = "matches it"
    lines.append(
        f"\nAgainst the rule-based detector with tuned thresholds ({baseline['macro_f1']:.3f} macro F1 on the same frames), "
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
        "![Rules, tuned thresholds](confusion_rules_tuned.png)",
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
    parser.add_argument("--hold-start", type=float, default=HOLD_START_SECONDS,
                        help="Use frames from this many seconds after each prompt (default 1.0).")
    parser.add_argument("--train-stride", type=int, default=3,
                        help="Train on every Nth frame; neighbouring frames are near-duplicates. "
                             "Evaluation always uses every frame. Default 3.")
    args = parser.parse_args(argv)

    df = load_sessions(args.data_dir)
    if df.empty:
        print(f"No sessions found in {args.data_dir}. Record some with: python -m tools.record_training_data")
        return None

    raw_frames = len(df)
    df, excluded = prepare(df, args.hold_start)
    for session_id, reason in excluded:
        print(f"Excluding session {session_id}: {reason}")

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
        "raw_frames": raw_frames,
        "sessions": sessions,
        "folds": folds,
        "per_class": {a: int((y == a).sum()) for a in ACTIONS},
        "hold_start": args.hold_start,
        "excluded": [{"session_id": s, "reason": r} for s, r in excluded],
    }
    dataset["train_stride"] = args.train_stride
    print(f"{dataset['frames']} frames, {sessions} sessions, {folds}-fold grouped cross-validation; "
          f"training on every {args.train_stride} frame(s)", flush=True)

    baselines = {}
    if "rule_action" in df.columns:
        baselines["Rules, original thresholds (v1.0)"] = score(y, df["rule_action"].to_numpy())
    rule_pred = tuned_rules_cv_predict(X, y, groups, cv, names)
    baselines["Rules, tuned thresholds"] = score(y, rule_pred)
    baselines["Rules, tuned thresholds"]["session_range"] = session_spread(y, rule_pred, groups)
    if "Rules, original thresholds (v1.0)" in baselines:
        baselines["Rules, original thresholds (v1.0)"]["session_range"] = session_spread(
            y, df["rule_action"].to_numpy(), groups)
    baseline = baselines["Rules, tuned thresholds"]
    for name, r in baselines.items():
        print(f"  {name}: accuracy {r['accuracy']:.3f}, macro F1 {r['macro_f1']:.3f}", flush=True)

    results, fitted, predictions = {}, {}, {}
    variants = [False] if args.no_augmentation else [False, True]
    for base_name, model in build_models(include_tensorflow=not args.no_tensorflow).items():
        for use_augmentation in variants:
            name = base_name + (AUGMENTED_SUFFIX if use_augmentation else "")
            started = time.perf_counter()
            pred = grouped_cv_predict(model, X, y, groups, cv, names, use_augmentation, args.train_stride)
            X_thin, y_thin = X[::args.train_stride], y[::args.train_stride]
            X_fit, y_fit = augment(X_thin, y_thin, names) if use_augmentation else (X_thin, y_thin)
            final = clone(model).fit(X_fit, y_fit)
            result = score(y, pred)
            result["session_range"] = session_spread(y, pred, groups)
            result["latency_ms"] = measure_latency_ms(final, X)
            result["augmented"] = use_augmentation
            result["train_seconds"] = round(time.perf_counter() - started, 1)
            results[name], fitted[name], predictions[name] = result, final, pred
            print(f"  {name}: accuracy {result['accuracy']:.3f}, macro F1 {result['macro_f1']:.3f}, "
                  f"{result['latency_ms']:.2f} ms/frame ({result['train_seconds']}s)", flush=True)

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
    save_confusion_png(y, rule_pred, "Rules, tuned thresholds",
                       os.path.join(args.reports_dir, "confusion_rules_tuned.png"))
    write_report(os.path.join(args.reports_dir, "model_comparison.md"), dataset, baselines, results, best)
    with open(os.path.join(args.reports_dir, "metrics.json"), "w") as f:
        json.dump({"dataset": dataset, "baselines": baselines, "models": results, "selected": best}, f, indent=2)

    print(classification_report(y, predictions[best], labels=ACTIONS, zero_division=0))
    print(f"Model saved to {args.model_out}; report in {args.reports_dir}/model_comparison.md")
    all_thresholds = rules.tune(X, y, names, lambda a, b: f1_score(a, b, labels=ACTIONS, average="macro",
                                                                   zero_division=0))
    with open(os.path.join(args.reports_dir, "rule_thresholds.json"), "w") as f:
        json.dump(all_thresholds.as_dict(), f, indent=2)
    print(f"Rule thresholds tuned on all sessions: {all_thresholds.as_dict()}")
    return {"best": best, "results": results, "baseline": baseline, "baselines": baselines}


if __name__ == "__main__":
    main()
