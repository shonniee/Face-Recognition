import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL = "face_recognition_sface_2021dec_int8_OE_3_2_0.onnx"

session = ort.InferenceSession(MODEL)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name


def get_embedding(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((112, 112))

    img = np.array(img).astype(np.float32)

    # HWC -> CHW
    img = np.transpose(img, (2, 0, 1))

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    embedding = session.run(
        [output_name],
        {input_name: img}
    )[0][0]

    return embedding


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


emb1 = get_embedding("face.jpg")
emb2 = get_embedding("face2.jpg")

score = cosine_similarity(emb1, emb2)

print("Embedding 1 shape:", emb1.shape)
print("Embedding 2 shape:", emb2.shape)
print()
print("Cosine Similarity:", score)