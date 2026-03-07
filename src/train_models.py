import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier


TRAIN_PATH = "../dataset/features.csv"
VAL_PATH = "../dataset/validation_features.csv"
TEST_PATH = "../dataset/test_features.csv"

REPORT_PATH = "../reports/model_results.csv"


def load_dataset(path):

    df = pd.read_csv(path)

    X = df.drop("label", axis=1)
    y = df["label"]

    return X, y


def train_models():

    # load datasets
    X_train, y_train = load_dataset(TRAIN_PATH)
    X_val, y_val = load_dataset(VAL_PATH)
    X_test, y_test = load_dataset(TEST_PATH)

    # scale features (fit only on train)
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    models = {
        "SVM": SVC(),
        "RandomForest": RandomForestClassifier(),
        "KNN": KNeighborsClassifier()
    }

    results = []

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        # validation evaluation
        y_val_pred = model.predict(X_val)

        val_acc = accuracy_score(y_val, y_val_pred)

        print(f"{name} Validation Accuracy: {val_acc:.4f}")

        # final test evaluation
        y_test_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_test_pred)
        precision = precision_score(y_test, y_test_pred, average="macro")
        recall = recall_score(y_test, y_test_pred, average="macro")
        f1 = f1_score(y_test, y_test_pred, average="macro")

        print(f"{name} Test Accuracy: {acc:.4f}")

        results.append({
            "model": name,
            "validation_accuracy": val_acc,
            "test_accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        joblib.dump(model, f"../models/{name}_model.pkl")

    joblib.dump(scaler, "../models/scaler.pkl")

    # save report
    report_df = pd.DataFrame(results)
    report_df.to_csv(REPORT_PATH, index=False)

    print("\nTraining complete.")
    print("Report saved to:", REPORT_PATH)


if __name__ == "__main__":
    train_models()