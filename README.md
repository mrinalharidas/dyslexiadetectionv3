# Dyslexia Detection & Real-Time Clinical Monitoring System

A real-time computer vision and deep learning application that tracks ocular gaze patterns via OpenCV and classifies dyslexia indicators using an LSTM neural network, paired with a Flask web interface and LLM-powered clinical feedback.

## Features
- **Real-Time Gaze Tracking (`eye_tracker.py`):** Uses OpenCV and MediaPipe to capture ocular fixation and movement data at 30+ FPS.
- **Deep Learning Classification (`lstm_dyslexia_model.py`, `predict_lstm_dyslexia.py`):** Trains and runs inference with an LSTM model (`best_lstm_model.h5` / `final_lstm_model.h5`) on preprocessed gaze sequences.
- **Web Interface & AI Assistant (`app.py`):** Flask web app with a chat endpoint (`/chat`) powered by Groq (`llama-3.3-70b-versatile`) and Google Gemini (`gemini-2.0-flash-lite`) to provide real-time user feedback based on `gaze_data.csv`.

## Project Structure
- `app.py` — Flask web server and `/chat` API endpoint
- `eye_tracker.py` — Real-time OpenCV/MediaPipe gaze-tracking pipeline
- `lstm_dyslexia_model.py` — LSTM model training script
- `predict_lstm_dyslexia.py` — Inference script for LSTM predictions
- `ml_dyslexia_predictor.py` / `dyslexiaml.py` — Classical ML baseline predictors
- `templates/` & `static/` — Frontend HTML/CSS/JS assets
- `requirements.txt` — Python dependencies
- `.env.example` — Template for required API keys

## Setup & Usage

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` (or set environment variables in your shell):
   ```powershell
   $env:GROQ_API_KEY="your_groq_api_key"
   $env:GEMINI_API_KEY="your_gemini_api_key"
   ```

4. **Run the application:**
   ```powershell
   python app.py
   ```
