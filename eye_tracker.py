import cv2
import mediapipe as mp
import numpy as np
import textwrap
import csv
import time

# MediaPipe setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Display paragraph
paragraph = (
    "Dyslexia is a common learning difference that affects a person's ability to read, write, and spell. "
    "It has nothing to do with intelligence, but it can make reading tasks more difficult. "
    "People with dyslexia may find it hard to decode words or may read more slowly. "
    "With the right support, such as structured reading programs and personalized teaching methods, "
    "individuals with dyslexia can thrive academically. In fact, many successful entrepreneurs, scientists, "
    "and artists have dyslexia and credit it for helping them think in creative and unique ways."
)
wrapped_text = textwrap.wrap(paragraph, width=60)

# CSV logging
csvfile = open("gaze_data.csv", "w", newline="")
fieldnames = ["T", "LX", "LY", "RX", "RY"]
writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
writer.writeheader()

# Landmark indices
LEFT_IRIS_IDX = [469, 470, 471, 472]
RIGHT_IRIS_IDX = [474, 475, 476, 477]

# Helper functions
def get_centroid(landmarks, indices):
    x = np.mean([landmarks[i].x for i in indices])
    y = np.mean([landmarks[i].y for i in indices])
    return x, y

# Webcam
cap = cv2.VideoCapture(0)
cv2.namedWindow("Gaze Tracker - Paragraph", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Gaze Tracker - Paragraph", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

print("Reading test running... Press ESC to exit")

start_time = time.time()
last_logged = 0
interval = 0.02  # 20 milliseconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    # Draw paragraph in blue
    y_offset = 30
    for line in wrapped_text:
        cv2.putText(frame, line, (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)  # Blue color
        y_offset += 25

    current_time = time.time()
    if results.multi_face_landmarks and current_time - last_logged >= interval:
        face_landmarks = results.multi_face_landmarks[0].landmark

        try:
            # Get normalized iris positions
            lx, ly = get_centroid(face_landmarks, LEFT_IRIS_IDX)
            rx, ry = get_centroid(face_landmarks, RIGHT_IRIS_IDX)

            # Normalize between -3 and +3 (approx)
            lx_n, ly_n = 6 * (lx - 0.5), 6 * (ly - 0.5)
            rx_n, ry_n = 6 * (rx - 0.5), 6 * (ry - 0.5)

            # Draw dots
            cv2.circle(frame, (int(lx * w), int(ly * h)), 4, (255, 0, 0), -1)
            cv2.circle(frame, (int(rx * w), int(ry * h)), 4, (0, 255, 0), -1)

            # Log
            T = round((current_time - start_time) * 1000, 1)  # in ms
            writer.writerow({"T": T, "LX": lx_n, "LY": ly_n, "RX": rx_n, "RY": ry_n})
            last_logged = current_time

        except Exception as e:
            print("Tracking error:", e)

    cv2.imshow("Gaze Tracker - Paragraph", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
csvfile.close()
cv2.destroyAllWindows()
