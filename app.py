import os
import time
import joblib  # For saving and loading the scaler
from flask import Flask, render_template, request, jsonify
import google.generativeai as genai
import subprocess
import google.api_core.exceptions
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import sys
import markdown2
import pandas as pd
import markdown2
from tensorflow.keras.models import load_model
from lstm_dyslexia_model import predict_dyslexia_likelihood, get_dyslexia_confidence, preprocess_sequence
from sklearn.preprocessing import MinMaxScaler  # Add this import for MinMaxScaler
from groq import Groq
# Initialize Flask app
app = Flask(__name__)

# Load LSTM model
lstm_model = load_model("final_lstm_model.h5")

# Define the path for the scaler
scaler_file = "scaler.pkl"

# Initialize scaler globally and load it if already saved
if os.path.exists(scaler_file):
    scaler = joblib.load(scaler_file)
else:
    # Initialize a new scaler if not found
    scaler = MinMaxScaler()  # Now MinMaxScaler is properly imported

# Fit and save the scaler on the first run
dummy_csv = "dataset/normal/sample.csv"
if os.path.exists(dummy_csv) and not os.path.exists(scaler_file):
    df_dummy = pd.read_csv(dummy_csv)
    preprocess_sequence(df_dummy, scaler=scaler, fit=True)  # Fit the scaler here
    joblib.dump(scaler, scaler_file)  # Save the fitted scaler to disk
    print("✅ Scaler fitted and saved successfully.")
else:
    print("❗ sample.csv not found! Please ensure it's available at dataset/normal/sample.csv or scaler already exists.")

# Configure Gemini for the chat responses
genai.configure(api_key=os.environ.get("GEMINI_API_KEY"))
model = genai.GenerativeModel("models/gemini-2.0-flash-lite")
# 1. Initialize Groq Client
# Tip: Store your key in an environment variable for safety!
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Current stable free-tier model (High speed)
MODEL_NAME = "llama-3.3-70b-versatile"

@app.route("/")
def home():
    return render_template("chat.html", bot_response=None)



@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message", "")
    try:
        # Prepare Context (Dyslexia logic)
        csv_path = "gaze_data.csv"
        if os.path.exists(csv_path):
            # Assuming your prediction function exists
            predicted_label, confidence = predict_dyslexia_likelihood(csv_path, lstm_model, scaler)
            context = f"Dyslexia Gaze Data: Label '{predicted_label}', Confidence {confidence:.2f}."
        else:
            context = "No gaze data available."

        # 2. Generate Completion using Groq
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": f"{context} Provide reading improvement tips and explain Pearson's dyslexia calculation results."
                },
                {
                    "role": "user",
                    "content": user_message,
                }
            ],
            model=MODEL_NAME,
        )

        # 3. Extract and format response
        ai_response = chat_completion.choices[0].message.content
        html_response = markdown2.markdown(ai_response)
        
        return jsonify({"response": html_response})

    except Exception as e:
        # Groq's error messages are very clear (e.g., 'Rate limit reached')
        return jsonify({"response": f"<p>Error: {str(e)}</p>"}), 500
@app.route('/start-tracker', methods=['POST'])
def start_tracker():
    python_executable = sys.executable
    tracker_script = os.path.join(os.getcwd(), "eye_tracker.py")

    try:
        subprocess.Popen([python_executable, tracker_script])
        return jsonify({"status": "Eye tracker started successfully"})
    except Exception as e:
        return jsonify({"status": f"Failed to start tracker: {str(e)}"}), 500

@app.route('/predict', methods=['POST'])
def predict():
    # Expecting the file to be uploaded as part of the request
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']

    # Check if the file is CSV
    if file.filename == '' or not file.filename.endswith('.csv'):
        return jsonify({"error": "Invalid file type. Please upload a CSV file."}), 400

    # Save the file to a temporary location
    file_path = os.path.join('temp', file.filename)
    file.save(file_path)

    # Get dyslexia prediction and confidence
    try:
        predicted_label, confidence = predict_dyslexia_likelihood(file_path, lstm_model, scaler)
        return jsonify({
            "predicted_label": predicted_label,
            "confidence": confidence
        })
    except Exception as e:
        return jsonify({"error": f"Error in prediction: {str(e)}"}), 500

@app.route('/confidence', methods=['POST'])
def get_confidence():
    # Expecting the file to be uploaded as part of the request
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']

    # Check if the file is CSV
    if file.filename == '' or not file.filename.endswith('.csv'):
        return jsonify({"error": "Invalid file type. Please upload a CSV file."}), 400

    # Save the file to a temporary location
    file_path = os.path.join('temp', file.filename)
    file.save(file_path)

    # Get dyslexia confidence
    try:
        confidence = get_dyslexia_confidence(file_path, lstm_model, scaler)
        return jsonify({
            "confidence": confidence
        })
    except Exception as e:
        return jsonify({"error": f"Error in calculating confidence: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True)
