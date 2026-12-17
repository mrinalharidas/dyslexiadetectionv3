import os
import joblib
import pandas as pd
from tensorflow.keras.models import load_model
from lstm_dyslexia_model import preprocess_sequence  # Import the preprocessing function

SEQUENCE_LENGTH = 100

# Function to predict dyslexia likelihood from a new file
def predict_dyslexia_likelihood(csv_path, model, scaler):
    df = pd.read_csv(csv_path)
    sequence = preprocess_sequence(df, scaler=scaler)  # Preprocess the data
    sequence = sequence.reshape(1, SEQUENCE_LENGTH, -1)  # Reshape for LSTM input
    prediction = model.predict(sequence)[0][0]
    
    predicted_label = "Dyslexic" if prediction > 0.5 else "Normal"
    confidence = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100

    # Print the prediction and confidence as required
    print(f"🧠 Predicted: {predicted_label} ({confidence:.2f}% confidence)")

    # Return predicted label and confidence
    return predicted_label, round(confidence, 2)

# Main entry point
if __name__ == "__main__":
    model_file = "final_lstm_model.h5"  # Path to the trained model
    scaler_file = "scaler.pkl"  # Path to the scaler

    # Load the trained model and scaler
    if os.path.exists(model_file):
        model = load_model(model_file)
        print("✅ Model loaded.")
    else:
        print("❌ Model not found.")
        exit()

    if os.path.exists(scaler_file):
        scaler = joblib.load(scaler_file)
        print("✅ Scaler loaded.")
    else:
        print("❌ Scaler not found.")
        exit()

    # Test file (replace with the actual path to your new test CSV file)
    test_file = "gaze_data.csv"

    if os.path.exists(test_file):
        predict_dyslexia_likelihood(test_file, model, scaler)
    else:
        print(f"❌ Test file '{test_file}' not found.")
