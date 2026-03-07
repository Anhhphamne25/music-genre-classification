import os
import librosa
import numpy as np
import pandas as pd

DATA_PATH = "../data"
TEST_PATH = "../data_test/test"
VALI_PATH = "../data_test/validation"
OUTPUT_DATA_PATH = "../dataset/features.csv"
OUTPUT_TEST_PATH = "../dataset/test_features.csv"
OUTPUT_VALI_PATH = "../dataset/validation_features.csv"


def split_audio(signal, sr, segment_duration=3):
    segment_length = sr * segment_duration
    segments = []

    for start in range(0, len(signal), segment_length):

        end = start + segment_length
        segment = signal[start:end]

        if len(segment) == segment_length:
            segments.append(segment)

    return segments


def extract_features(signal, sr):

    features = []

    # MFCC
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
    features.extend(np.mean(mfcc, axis=1))

    # Spectral centroid
    spectral_centroid = librosa.feature.spectral_centroid(y=signal, sr=sr)
    features.append(np.mean(spectral_centroid))

    # Spectral bandwidth
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=signal, sr=sr)
    features.append(np.mean(spectral_bandwidth))

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(signal)
    features.append(np.mean(zcr))

    # Tempo
    tempo, _ = librosa.beat.beat_track(y=signal, sr=sr)
    features.append(float(np.mean(tempo)))

    return features


def build_dataset(input, output):

    X = []
    y = []

    for genre in os.listdir(input):

        genre_path = os.path.join(input, genre)

        print("Processing:", genre)

        for file in os.listdir(genre_path):

            file_path = os.path.join(genre_path, file)

            try:
                signal, sr = librosa.load(file_path, duration=30)
            except Exception as e:
                print("Skipping file:", file_path)
                continue

            segments = split_audio(signal, sr)

            for segment in segments:

                features = extract_features(segment, sr)

                X.append(features)
                y.append(genre)

    feature_names = (
            [f"mfcc_{i + 1}" for i in range(13)] +
            ["spectral_centroid", "spectral_bandwidth", "zcr", "tempo"]
    )

    dataset = pd.DataFrame(X, columns=feature_names)

    dataset["label"] = y

    dataset.to_csv(output, index=False)

    print("\nDataset saved:", output)
    print("Shape:", dataset.shape)


if __name__ == "__main__":
    print("Building training dataset...")
    build_dataset(DATA_PATH, OUTPUT_DATA_PATH)
    print("\nBuilding test dataset...")
    build_dataset(TEST_PATH, OUTPUT_TEST_PATH)
    print("\nBuilding validation dataset...")
    build_dataset(VALI_PATH, OUTPUT_VALI_PATH)