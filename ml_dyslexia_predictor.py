import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import math

def entropy(x, bins=10):
    hist, _ = np.histogram(x, bins=bins, density=True)
    hist = hist[hist > 0]
    return -np.sum(hist * np.log(hist))

def group_by_thresh(values, threshold):
    group = []
    for v in values:
        if v < threshold:
            group.append(v)
        elif group:
            yield group
            group = []
    if group:
        yield group

def extract_features(df):
    # Rename columns to standard names for processing
    df = df.rename(columns={
        'T': 'timestamp',
        'LX': 'left_eye_x',
        'LY': 'left_eye_y',
        'RX': 'right_eye_x',
        'RY': 'right_eye_y'
    })

    for col in ['left_eye_x', 'left_eye_y', 'right_eye_x', 'right_eye_y']:
        if len(df[col]) >= 7:
            df[col] = savgol_filter(df[col], window_length=7, polyorder=2)

    df['avg_x'] = (df['left_eye_x'] + df['right_eye_x']) / 2
    df['avg_y'] = (df['left_eye_y'] + df['right_eye_y']) / 2
    df['velocity'] = np.sqrt(np.diff(df['avg_x'], prepend=df['avg_x'].iloc[0])**2 +
                             np.diff(df['avg_y'], prepend=df['avg_y'].iloc[0])**2)

    fixation_groups = [len(group) for group in group_by_thresh(df['velocity'], 2.0)]

    features = {
        'avg_fixation': np.mean(fixation_groups) if fixation_groups else 0,
        'backtrack_count': np.sum(np.diff(df['avg_x']) < -3),
        'reading_time': df['timestamp'].iloc[-1] - df['timestamp'].iloc[0],
        'entropy': entropy(df['avg_x']),
        'line_jumps': np.sum(np.abs(np.diff(df['avg_y'])) > 20)
    }
    return list(features.values())

def load_dataset(folder):
    X, y = [], []
    for label, category in enumerate(['normal', 'dyslexic']):
        category_path = os.path.join(folder, category)
        for file in os.listdir(category_path):
            if file.endswith('.csv'):
                path = os.path.join(category_path, file)
                df = pd.read_csv(path)
                features = extract_features(df)
                X.append(features)
                y.append(label)
    return np.array(X), np.array(y)

def predict_likelihood(csv_path):
    model = joblib.load("dyslexia_model.pkl")
    df = pd.read_csv(csv_path)
    features = extract_features(df)
    prediction = model.predict_proba([features])[0]
    likelihood = round(prediction[1] * 100, 2)
    print(f"\U0001f9e0 Predicted Dyslexia Likelihood: {likelihood}%")
    return likelihood

if __name__ == "__main__":
    dataset_folder = "dataset"
    X, y = load_dataset(dataset_folder)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=["Normal", "Dyslexic"]))

    joblib.dump(model, "dyslexia_model.pkl")
    print("✅ Model trained and saved as dyslexia_model.pkl")

    # Optional: test on a new file
    test_file = "gaze_data.csv"
    if os.path.exists(test_file):
        predict_likelihood(test_file)