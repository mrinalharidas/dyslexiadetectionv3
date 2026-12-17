import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import entropy


def calculate_dyslexia_likelihood(csv_path):
    df = pd.read_csv(csv_path)

    # Smooth gaze data
    for col in ['left_eye_x', 'left_eye_y', 'right_eye_x', 'right_eye_y']:
        if len(df[col]) >= 7:
            df[col] = savgol_filter(df[col], window_length=7, polyorder=2)

    # Calculate average gaze point (center of eyes)
    df['avg_x'] = (df['left_eye_x'] + df['right_eye_x']) / 2
    df['avg_y'] = (df['left_eye_y'] + df['right_eye_y']) / 2

    # Calculate gaze velocity
    df['velocity'] = np.sqrt(np.diff(df['avg_x'], prepend=df['avg_x'].iloc[0])**2 +
                             np.diff(df['avg_y'], prepend=df['avg_y'].iloc[0])**2)

    # --- Metric 1: Fixation Duration ---
    fixation_thresh = 2.0
    fixation_durations = []
    count = 0
    for v in df['velocity']:
        if v < fixation_thresh:
            count += 1
        else:
            if count > 0:
                fixation_durations.append(count)
                count = 0
    if count > 0:
        fixation_durations.append(count)

    avg_fixation = np.mean(fixation_durations) if fixation_durations else 0
    fixation_score = min(avg_fixation / 20.0, 1.0)

    # --- Metric 2: Backtracking ---
    backtrack_count = np.sum(np.diff(df['avg_x']) < -3)
    backtrack_score = min(backtrack_count / 30.0, 1.0)

    # --- Metric 3: Reading Speed ---
    total_time = df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]
    reading_speed_score = min(1.0 - (total_time / 30.0), 1.0)  # Penalize high total time
    reading_speed_score = max(reading_speed_score, 0.0)

    # --- Metric 4: Gaze Entropy ---
    bins_x = pd.cut(df['avg_x'], bins=10, labels=False)
    prob_x = bins_x.value_counts(normalize=True).values
    entropy_score = min(entropy(prob_x) / 2.5, 1.0) if len(prob_x) > 1 else 0.0

    # --- Metric 5: Line Jumps ---
    jumps = np.abs(np.diff(df['avg_y']))
    line_jumps = np.sum(jumps > 20)
    line_jump_score = min(line_jumps / 30.0, 1.0)

    # Weighted sum of scores
    weighted_score = (
        0.25 * fixation_score +
        0.20 * backtrack_score +
        0.20 * entropy_score +
        0.15 * (1.0 - reading_speed_score) +  # slow reading boosts likelihood
        0.20 * line_jump_score
    )

    likelihood_percent = round(weighted_score * 100, 2)
    return likelihood_percent


if __name__ == "__main__":
    csv_file = "gaze_data.csv"
    likelihood = calculate_dyslexia_likelihood(csv_file)
    print(f"Estimated Dyslexia Likelihood: {likelihood}%")
