import os
import sys
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath("."))

from ai.feature_extractor import get_feature_names


def main():
    input_path = "data/ml/movement_samples.csv"
    model_output_path = "models/movement_classifier.pkl"
    report_output_path = "models/movement_classifier_report.txt"

    if not os.path.exists(input_path):
        print(f"Dataset not found: {input_path}")
        print("Run the data collector first.")
        return

    os.makedirs("models", exist_ok=True)

    df = pd.read_csv(input_path)

    if df.empty:
        print("Dataset is empty. Collect movement samples first.")
        return

    feature_names = get_feature_names()

    missing_features = [col for col in feature_names if col not in df.columns]

    if missing_features:
        print("Missing feature columns:")
        print(missing_features)
        return

    X = df[feature_names]
    y = df["label"]

    print("Dataset loaded.")
    print(f"Total samples: {len(df)}")
    print("\nClass counts:")
    print(y.value_counts())

    if y.nunique() < 2:
        print("You need at least 2 movement classes to train a model.")
        return

    min_class_count = y.value_counts().min()

    if min_class_count < 2:
        print("Each class needs at least 2 samples.")
        print("Collect more data before training.")
        return

    stratify = y if min_class_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=stratify,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=model.classes_)

    print("\nModel trained.")
    print(f"Accuracy: {accuracy:.3f}")

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print(pd.DataFrame(matrix, index=model.classes_, columns=model.classes_))

    joblib.dump(
        {
            "model": model,
            "feature_names": feature_names,
            "classes": list(model.classes_),
        },
        model_output_path,
    )

    with open(report_output_path, "w") as file:
        file.write(f"Accuracy: {accuracy:.3f}\n\n")
        file.write("Classification Report:\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(pd.DataFrame(matrix, index=model.classes_, columns=model.classes_).to_string())

    print(f"\nModel saved to: {model_output_path}")
    print(f"Report saved to: {report_output_path}")


if __name__ == "__main__":
    main()