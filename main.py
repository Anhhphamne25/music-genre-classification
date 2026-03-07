import os
import joblib
import numpy as np
import librosa
from collections import Counter
import warnings

warnings.filterwarnings("ignore")

from src.build_dataset import extract_features, split_audio


MODEL_PATHS = {
    "SVM": "./models/SVM_model.pkl",
    "RandomForest": "./models/RandomForest_model.pkl",
    "KNN": "./models/KNN_model.pkl"
}

MODELS = {name: joblib.load(path) for name, path in MODEL_PATHS.items()}

SCALER = joblib.load("./models/scaler.pkl")


def predict_audio(audio_path):

    try:
        signal, sr = librosa.load(audio_path, duration=30)
    except:
        print("Error loading:", audio_path)
        return None

    segments = split_audio(signal, sr)

    if len(segments) == 0:
        print("Audio too short:", audio_path)
        return None

    results = {}

    for model_name, model in MODELS.items():

        predictions = []

        for segment in segments:

            features = extract_features(segment, sr)

            features = np.array(features).reshape(1, -1)

            features = SCALER.transform(features)

            pred = model.predict(features)[0]

            predictions.append(pred)

        final_pred = Counter(predictions).most_common(1)[0][0]

        results[model_name] = {
            "segments": predictions,
            "final": final_pred
        }

    return results


def run_on_folder(folder_path):

    for file in os.listdir(folder_path):

        if file.lower().endswith(".wav"):

            path = os.path.join(folder_path, file)

            results = predict_audio(path)

            if results is None:
                continue

            print("\n==========================")
            print("File:", file)

            for model_name, pred in results.items():

                print(f"\nModel: {model_name}")

                print("Segments:", pred["segments"])

                print("Final:", pred["final"])


if __name__ == "__main__":

    input_path = "datademo"

    if os.path.isfile(input_path):

        results = predict_audio(input_path)

        if results:

            print("\nPrediction results")

            for model_name, pred in results.items():

                print("\n Model:", model_name)

                print("Segments:", pred["segments"])

                print("Final:", pred["final"])

    elif os.path.isdir(input_path):

        run_on_folder(input_path)

    else:

        print("Invalid path")