import cv2

from utils import (
    load_model,
    load_face_detector,
    get_embedding
)

MODEL_PATH = "models/face_recognition_sface_2021dec_int8_OE_3_2_0.onnx"

session = load_model(MODEL_PATH)

detector = load_face_detector()

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    embedding = get_embedding(frame, session, detector)

    if embedding is not None:

        print(embedding.shape)

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()