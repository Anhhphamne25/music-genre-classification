import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier


DATASET_PATH = "../dataset/features.csv"


def train_models():

    df = pd.read_csv(DATASET_PATH)

    X = df.drop("label", axis=1)
    y = df["label"]

    # scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "SVM": SVC(),
        "RandomForest": RandomForestClassifier(),
        "KNN": KNeighborsClassifier()
    }

    results = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        print(f"{name} Accuracy: {acc:.4f}")

        results[name] = acc

        joblib.dump(model, f"../models/{name}_model.pkl")

    joblib.dump(scaler, "../models/scaler.pkl")

    print("\nModel training complete.")
    print("Results:", results)


if __name__ == "__main__":
    train_models()