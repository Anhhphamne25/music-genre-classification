import os
import joblib
import numpy as np
import librosa
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

from src.build_dataset import extract_features, split_audio

MODELS = {
    "SVM": "./models/SVM_model.pkl",
    "RandomForest": "./models/RandomForest_model.pkl",
    "KNN": "./models/KNN_model.pkl"
}

SCALER = joblib.load("./models/scaler.pkl")

def predict_audio(audio_path):

    signal, sr = librosa.load(audio_path, duration=30)

    segments = split_audio(signal, sr)

    results = {}

    for model_name, model_path in MODELS.items():

        model = joblib.load(model_path)

        predictions = []

        for segment in segments:

            features = extract_features(segment, sr)

            features = np.array(features).reshape(1, -1)
            features = SCALER.transform(features)

            pred = model.predict(features)[0]

            predictions.append(pred)

        # majority voting
        final_pred = Counter(predictions).most_common(1)[0][0]

        results[model_name] = {
            "segments": predictions,
            "final": final_pred
        }

    return results


def run_on_folder(folder_path):

    for file in os.listdir(folder_path):

        if file.endswith(".wav"):

            path = os.path.join(folder_path, file)

            results = predict_audio(path)

            print("\nFile:", file)

            for model, pred in results.items():

                print(model, "→", pred)


if __name__ == "__main__":

    input_path = "datademo"

    if os.path.isfile(input_path):

        results = predict_audio(input_path)

        print("\nPrediction results:")

        for model, pred in results.items():

            print(model, "→", pred)

    elif os.path.isdir(input_path):

        run_on_folder(input_path)

    else:

        print("Invalid path")