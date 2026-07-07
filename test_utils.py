from utils import load_model, load_face_detector

MODEL_PATH = "models/face_recognition_sface_2021dec_int8_OE_3_2_0.onnx"

session = load_model(MODEL_PATH)

detector = load_face_detector()

print("\nEverything loaded successfully!")