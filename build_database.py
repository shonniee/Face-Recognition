import os
import cv2

from utils import (
    load_model,
    load_face_detector,
    get_embedding,
    save_database,
)

# -----------------------------
# Project Paths
# -----------------------------
MODEL_PATH = os.path.join(
    "models",
    "face_recognition_sface_2021dec_int8_OE_3_2_0.onnx"
)

DATASET_DIR = "dataset"

DATABASE_PATH = os.path.join(
    "database",
    "embeddings.pkl"
)


def main():
    print("Loading model...")
    session = load_model(MODEL_PATH)

    print("Loading face detector...")
    detector = load_face_detector()

    print("\nScanning dataset...")

    database = {}

    people = sorted(os.listdir(DATASET_DIR))

    for person in people:
        person_path = os.path.join(DATASET_DIR, person)

        if not os.path.isdir(person_path):
            continue

        print(f"\nPerson: {person}")

        database[person] = []

        images = sorted(os.listdir(person_path))

        for image_name in images:

            image_path = os.path.join(person_path, image_name)

            image = cv2.imread(image_path)

            if image is None:
                print(f"  Could not read {image_name}")
                continue

            # NOTE:
            # get_embedding() expects (image, session, detector)
            embedding = get_embedding(
                image,
                session,
                detector
            )

            if embedding is None:
                print(f"  No face detected: {image_name}")
                continue

            database[person].append(embedding)

            print(f"  Added {image_name}")

    print("\nDatabase Summary")

    for person in database:
        print(f"{person}: {len(database[person])} embeddings")

    # Create database folder if it doesn't exist
    os.makedirs("database", exist_ok=True)

    # Save embeddings to disk
    save_database(database, DATABASE_PATH)

    print(f"\nDatabase saved to: {DATABASE_PATH}")


if __name__ == "__main__":
    main()