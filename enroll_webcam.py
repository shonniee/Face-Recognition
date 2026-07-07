import cv2
import mediapipe as mp

# -----------------------------
# MediaPipe Face Detector
# -----------------------------
mp_face = mp.solutions.face_detection

detector = mp_face.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.6
)

# -----------------------------
# Open Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit()

print("Press 'q' to quit.")

# -----------------------------
# Main Loop
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = detector.process(rgb)

    if results.detections:

        h, w, _ = frame.shape

        for det in results.detections:

            bbox = det.location_data.relative_bounding_box

            # Original bounding box
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            # -----------------------------
            # Expand box by 20%
            # -----------------------------
            margin_x = int(0.20 * bw)
            margin_y = int(0.20 * bh)

            x = max(0, x - margin_x)
            y = max(0, y - margin_y)

            x2 = min(w, x + bw + 2 * margin_x)
            y2 = min(h, y + bh + 2 * margin_y)

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Crop face
            face = frame[y:y2, x:x2]

            if face.size > 0:

                face = cv2.resize(face, (112, 112))

                cv2.imshow("Face Crop", face)

    cv2.imshow("Enrollment", frame)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()