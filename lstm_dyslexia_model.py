import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking, Bidirectional, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report
import tensorflow as tf
import joblib  # Importing joblib for saving/loading the scaler


SEQUENCE_LENGTH = 100

# Function for entropy calculation
def entropy(x, bins=10):
    hist, _ = np.histogram(x, bins=bins, density=True)
    hist = hist[hist > 0]
    return -np.sum(hist * np.log(hist))

# Grouping values based on threshold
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

# Feature extraction from gaze data
def extract_features(df):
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

# Preprocess the gaze data and apply scaling
def preprocess_sequence(df, scaler=None, fit=False):
    df = df.rename(columns={
        'T': 'timestamp',
        'LX': 'left_eye_x',
        'LY': 'left_eye_y',
        'RX': 'right_eye_x',
        'RY': 'right_eye_y'
    })

    features = extract_features(df)
    features = np.array(features).reshape(1, -1)  # Shape (1, num_features)

    # If scaler is provided, only transform the features
    if scaler:
        if fit:  # Fit the scaler only once during initialization
            scaler.fit(features)  # Fit it on the first set of data
        features = scaler.transform(features)  # Transform using the fitted scaler

    # Pad to SEQUENCE_LENGTH
    if features.shape[0] < SEQUENCE_LENGTH:
        pad = np.zeros((SEQUENCE_LENGTH - features.shape[0], features.shape[1]))
        features = np.vstack((features, pad))
    else:
        features = features[:SEQUENCE_LENGTH]

    return features

# Load the dataset and apply preprocessing
def load_dataset(folder, scaler=None):
    X, y = [], []
    scaler_fitted = False
    for label, category in enumerate(['normal', 'Dyslexic']):
        category_path = os.path.join(folder, category)
        for file in os.listdir(category_path):
            if file.endswith('.csv'):
                path = os.path.join(category_path, file)
                df = pd.read_csv(path)
                fit = not scaler_fitted
                seq = preprocess_sequence(df, scaler=scaler, fit=fit)
                X.append(seq)
                y.append(label)
                scaler_fitted = True  # Mark the scaler as fitted after the first file
    return np.array(X), np.array(y)

# Create the LSTM model
def create_lstm_model(input_shape):
    model = Sequential()
    model.add(Masking(mask_value=0., input_shape=input_shape))
    model.add(Bidirectional(LSTM(64, return_sequences=True)))
    model.add(BatchNormalization())
    model.add(Dropout(0.4))
    model.add(Bidirectional(LSTM(32)))
    model.add(BatchNormalization())
    model.add(Dropout(0.4))
    model.add(Dense(1, activation='sigmoid'))  # Binary classification
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Function to predict dyslexia likelihood from a new file
def predict_dyslexia_likelihood(csv_path, model, scaler):
    df = pd.read_csv(csv_path)
    sequence = preprocess_sequence(df, scaler=scaler)  # No need to fit here, just transform
    sequence = sequence.reshape(1, SEQUENCE_LENGTH, -1)  # Reshape for LSTM input
    prediction = model.predict(sequence)[0][0]
    
    predicted_label = "Dyslexic" if prediction > 0.5 else "Normal"
    confidence = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100

    # Print the prediction and confidence as required
    print(f"🧠 Predicted: {predicted_label} ({confidence:.2f}% confidence)")

    # Return predicted label and confidence
    return predicted_label, round(confidence, 2)

# Function to get dyslexia confidence
def get_dyslexia_confidence(csv_path, model, scaler):
    df = pd.read_csv(csv_path)
    sequence = preprocess_sequence(df, scaler)
    sequence = sequence.reshape(1, SEQUENCE_LENGTH, -1)
    prediction = model.predict(sequence)[0][0]
    confidence = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100
    return round(confidence, 2)

# Main entry point
if __name__ == "__main__":
    dataset_folder = "dataset"
    scaler_file = "scaler.pkl"

    # Load dataset and fit the scaler on the training data
    if os.path.exists(scaler_file):
        scaler = joblib.load(scaler_file)
    else:
        scaler = MinMaxScaler()

    X, y = load_dataset(dataset_folder, scaler)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = create_lstm_model((SEQUENCE_LENGTH, X.shape[2]))

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ModelCheckpoint("best_lstm_model.h5", save_best_only=True)
    ]

    # Train the model
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=60,
        batch_size=16,
        callbacks=callbacks
    )

    model.save("final_lstm_model.h5")
    print("✅ LSTM model trained and saved.")

    # Save the scaler
    joblib.dump(scaler, scaler_file)
    print("✅ Scaler saved.")

    # Evaluate the model
    print("\n🔍 Evaluating model on test data...")
    y_pred_probs = model.predict(X_test)
    y_pred = (y_pred_probs > 0.5).astype(int)

    print(f"\n📊 Classification Report:\n{classification_report(y_test, y_pred, target_names=['Normal', 'Dyslexic'])}")

    # Optional: Predict on new data
    test_file = "gaze_data.csv"
    if os.path.exists(test_file):
        predict_dyslexia_likelihood(test_file, model, scaler)
