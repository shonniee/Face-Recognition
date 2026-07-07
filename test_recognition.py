import os
import cv2

from utils import (
    load_model,
    load_face_detector,
    get_embedding,
    load_database,
    find_best_match,
)

# -----------------------------
# Project Paths
# -----------------------------
MODEL_PATH = os.path.join(
    "models",
    "face_recognition_sface_2021dec_int8_OE_3_2_0.onnx"
)

TEST_IMAGE = os.path.join(
    "dataset",
    "anshul",
    "7.jpg"
)

print("Loading model...")
session = load_model(MODEL_PATH)

print("Loading face detector...")
detector = load_face_detector()

print("Loading database...")
database = load_database()

print("Reading test image...")
image = cv2.imread(TEST_IMAGE)

if image is None:
    raise ValueError("Could not read test image.")

embedding = get_embedding(
    image,
    session,
    detector
)

if embedding is None:
    raise ValueError("No face detected.")

name, similarity = find_best_match(
    embedding,
    database
)

print("\nRecognition Result")
print("------------------")
print(f"Name       : {name}")
print(f"Similarity : {similarity:.4f}")