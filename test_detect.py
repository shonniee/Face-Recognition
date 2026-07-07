import cv2

from utils import (
    load_face_detector,
    detect_face
)

detector = load_face_detector()

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    box = detect_face(frame, detector)

    if box is not None:

        x, y, x2, y2 = box

        cv2.rectangle(
            frame,
            (x, y),
            (x2, y2),
            (0,255,0),
            2
        )

    cv2.imshow("Face Detection", frame)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()