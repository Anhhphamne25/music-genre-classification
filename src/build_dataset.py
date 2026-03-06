import os
import librosa
import numpy as np
import pandas as pd

DATA_PATH = "../data"
OUTPUT_PATH = "../dataset/features.csv"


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


def build_dataset():

    X = []
    y = []

    for genre in os.listdir(DATA_PATH):

        genre_path = os.path.join(DATA_PATH, genre)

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

    dataset = pd.DataFrame(X)

    dataset["label"] = y

    dataset.to_csv(OUTPUT_PATH, index=False)

    print("\nDataset saved:", OUTPUT_PATH)
    print("Shape:", dataset.shape)


if __name__ == "__main__":
    build_dataset()