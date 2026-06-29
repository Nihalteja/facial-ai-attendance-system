import json
import numpy as np
from deepface import DeepFace
from backend.models import User

def get_embedding(img_np: np.ndarray) -> list[float] | None:
    """
    Extracts a 512-dimensional face embedding using DeepFace (ArcFace model).
    """
    try:
        # DeepFace represent returns a list of dictionaries, one for each face detected.
        # Enforce detection is False to allow embeddings even if standard detection is tricky,
        # but we use 'opencv' backend which is quick and matches our client-side setup.
        results = DeepFace.represent(
            img_path=img_np,
            model_name="ArcFace",
            enforce_detection=False,
            detector_backend="opencv"
        )
        if results and len(results) > 0:
            return results[0]["embedding"]
    except Exception as e:
        print(f"Error extracting face embedding: {e}")
    return None

def calculate_cosine_distance(embedding1: list[float], embedding2: list[float]) -> float:
    """
    Calculates the cosine distance between two embedding vectors.
    Cosine Distance = 1 - Cosine Similarity
    Range: [0, 2], where 0 means identical direction, 1 means orthogonal, 2 means opposite.
    """
    a = np.array(embedding1)
    b = np.array(embedding2)
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 2.0  # Return maximum distance if a vector is zero
        
    similarity = dot_product / (norm_a * norm_b)
    return float(1.0 - similarity)

def find_best_match(query_embedding: list[float], users: list[User], threshold: float = 0.68) -> tuple[User | None, float]:
    """
    Finds the user with the closest face embedding under the specified distance threshold.
    Default threshold for ArcFace with Cosine distance is 0.68.
    """
    best_user = None
    min_distance = 2.0  # Start with max possible cosine distance

    for user in users:
        try:
            registered_embedding = json.loads(user.embedding)
            distance = calculate_cosine_distance(query_embedding, registered_embedding)
            if distance < min_distance:
                min_distance = distance
                best_user = user
        except Exception as e:
            print(f"Error comparing with user {user.employee_id}: {e}")
            continue

    if min_distance <= threshold:
        return best_user, min_distance
        
    return None, min_distance
