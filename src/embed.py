"""Turn a face image into an embedding, and compare embeddings.

Unlike face_recognition.compare_faces in the essay, we keep the raw distance
instead of a yes/no answer. The yes/no depends on a threshold, and choosing that
threshold is exactly the security trade-off (false accepts vs false rejects),
so we decide it later, in the analysis, from the data.
"""
import numpy as np
from deepface import DeepFace


def get_embedding(img_bgr: np.ndarray, model: str, detector: str):
    """Return (embedding, face_confidence), or (None, None) if no face is detected.

    A detection failure is recorded separately from a wrong match: the essay's
    'N' mixed the two together.
    """
    try:
        faces = DeepFace.represent(img_path=img_bgr, model_name=model,
                                   detector_backend=detector, enforce_detection=True)
    except ValueError:
        return None, None
    # LFW photos sometimes contain background faces: keep the largest one.
    best = max(faces, key=lambda f: f["facial_area"]["w"] * f["facial_area"]["h"])
    return np.asarray(best["embedding"], dtype=np.float64), best.get("face_confidence")


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
