import cv2

from utils import (
    load_face_detector,
    detect_face,
    crop_face
)

detector = load_face_detector()

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    box = detect_face(frame, detector)

    if box is not None:

        face = crop_face(frame, box)

        cv2.imshow("Face", face)

        x, y, x2, y2 = box

        cv2.rectangle(
            frame,
            (x, y),
            (x2, y2),
            (0,255,0),
            2
        )

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()