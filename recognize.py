import os
import cv2

from utils import (
    load_model,
    load_face_detector,
    get_embedding,
    load_database,
    find_best_match,
)

# =====================================================
# Project Paths
# =====================================================

MODEL_PATH = os.path.join(
    "models",
    "face_recognition_sface_2021dec_int8_OE_3_2_0.onnx"
)

# =====================================================
# Load Everything
# =====================================================

print("Loading model...")
session = load_model(MODEL_PATH)

print("Loading face detector...")
detector = load_face_detector()

print("Loading database...")
database = load_database()

# =====================================================
# Open Webcam
# =====================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

print("\nPress Q to quit.\n")

# =====================================================
# Main Loop
# =====================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    embedding = get_embedding(
        frame,
        session,
        detector
    )

    name = "No Face"
    similarity = 0.0

    if embedding is not None:

        name, similarity = find_best_match(
            embedding,
            database
        )

    cv2.putText(
        frame,
        f"{name}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"{similarity:.2f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Face Recognition",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =====================================================
# Cleanup
# =====================================================

cap.release()
cv2.destroyAllWindows()