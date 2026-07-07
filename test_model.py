import cv2

from utils import (
    load_model,
    load_face_detector,
    detect_face,
    crop_face,
    preprocess,
    run_model
)

MODEL_PATH = "models/face_recognition_sface_2021dec_int8_OE_3_2_0.onnx"

session = load_model(MODEL_PATH)
detector = load_face_detector()

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    box = detect_face(frame, detector)

    if box is not None:

        face = crop_face(frame, box)

        tensor = preprocess(face)

        embedding = run_model(tensor, session)

        print(embedding.shape)

        cv2.imshow("Face", face)

    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()