"""
utils.py

Utility functions for Face Recognition Project
"""

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import pickle


# =====================================================
# Load ONNX Face Recognition Model
# =====================================================

def load_model(model_path):

    session = ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"]
    )

    print("✓ SFace model loaded")

    return session


# =====================================================
# Load MediaPipe Face Detector
# =====================================================

def load_face_detector(confidence=0.6):

    detector = mp.solutions.face_detection.FaceDetection(
        model_selection=0,
        min_detection_confidence=confidence
    )

    print("✓ Face detector loaded")

    return detector


# =====================================================
# Detect Face
# =====================================================

def detect_face(image, detector):
    """
    Detects the largest face in an image.

    Parameters
    ----------
    image : BGR image (OpenCV)

    detector : MediaPipe detector

    Returns
    -------
    (x, y, x2, y2)

    OR

    None
    """

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = detector.process(rgb)

    if not results.detections:
        return None

    h, w, _ = image.shape

    largest_area = 0
    best_box = None

    for detection in results.detections:

        bbox = detection.location_data.relative_bounding_box

        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)

        bw = int(bbox.width * w)
        bh = int(bbox.height * h)

        area = bw * bh

        if area > largest_area:

            largest_area = area

            margin_x = int(0.20 * bw)
            margin_y = int(0.20 * bh)

            x = max(0, x - margin_x)
            y = max(0, y - margin_y)

            x2 = min(w, x + bw + 2 * margin_x)
            y2 = min(h, y + bh + 2 * margin_y)

            best_box = (x, y, x2, y2)

    return best_box
# =====================================================
# Crop Face
# =====================================================

def crop_face(image, box, size=(112, 112)):
    """
    Crops a detected face and resizes it.

    Parameters
    ----------
    image : BGR image

    box : (x, y, x2, y2)

    size : output size

    Returns
    -------
    Cropped face
    """

    if box is None:
        return None

    x, y, x2, y2 = box

    face = image[y:y2, x:x2]

    if face.size == 0:
        return None

    face = cv2.resize(face, size)

    return face

# =====================================================
# Preprocess Face
# =====================================================

def preprocess(face):
    """
    Converts a cropped face into the format expected
    by the SFace ONNX model.

    Input:
        (112,112,3) uint8

    Output:
        (1,3,112,112) float32
    """

    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

    face = face.astype(np.float32)

    face = np.transpose(face, (2, 0, 1))

    face = np.expand_dims(face, axis=0)

    return face

# =====================================================
# Run SFace Model
# =====================================================

def run_model(face_tensor, session):
    """
    Runs the SFace ONNX model.

    Parameters
    ----------
    face_tensor : np.ndarray
        Shape (1,3,112,112)

    session : onnxruntime.InferenceSession

    Returns
    -------
    embedding : np.ndarray
        Shape (128,)
    """

    input_name = session.get_inputs()[0].name

    output = session.run(
        None,
        {input_name: face_tensor}
    )

    embedding = output[0].flatten()

    return embedding

    # =====================================================
# Get Face Embedding
# =====================================================

def get_embedding(image, session, detector):
    """
    Complete face recognition pipeline.

    Parameters
    ----------
    image : BGR image

    session : ONNX Runtime session

    detector : MediaPipe detector

    Returns
    -------
    embedding : np.ndarray (128,)

    OR

    None if no face detected.
    """

    box = detect_face(image, detector)

    if box is None:
        return None

    face = crop_face(image, box)

    if face is None:
        return None

    tensor = preprocess(face)

    embedding = run_model(tensor, session)

    return embedding

    # =====================================================
# Cosine Similarity
# =====================================================

def cosine_similarity(a, b):
    """
    Computes cosine similarity between two embeddings.
    """

    a = np.asarray(a)
    b = np.asarray(b)

    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# =====================================================
# Save Database
# =====================================================

def save_database(database, filename="database/embeddings.pkl"):
    """
    Saves the embedding database.
    """

    with open(filename, "wb") as f:
        pickle.dump(database, f)

    print(f"✓ Database saved to {filename}")


# =====================================================
# Load Database
# =====================================================

def load_database(filename="database/embeddings.pkl"):
    """
    Loads the embedding database.
    """

    with open(filename, "rb") as f:
        database = pickle.load(f)

    print(f"✓ Database loaded from {filename}")

    return database

# =====================================================
# Find Best Match
# =====================================================

def find_best_match(embedding, database, threshold=0.60):
    """
    Finds the most similar person in the database.

    Parameters
    ----------
    embedding : np.ndarray
        Query embedding.

    database : dict
        {
            "person1": [emb1, emb2, ...],
            "person2": [emb1, emb2, ...]
        }

    threshold : float
        Minimum cosine similarity required to
        recognize a person.

    Returns
    -------
    best_name : str

    best_similarity : float
    """

    best_name = "Unknown"
    best_similarity = -1.0

    for person, embeddings in database.items():

        for stored_embedding in embeddings:

            similarity = cosine_similarity(
                embedding,
                stored_embedding
            )

            if similarity > best_similarity:

                best_similarity = similarity
                best_name = person

    # Debug output
    print(f"Best Match      : {best_name}")
    print(f"Best Similarity : {best_similarity:.4f}")

    if best_similarity < threshold:
        best_name = "Unknown"

    return best_name, best_similarity