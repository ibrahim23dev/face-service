"""
Similarity Utilities.

Cosine similarity and distance calculations for face embedding comparison.
All thresholds come from application settings — never hardcoded.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from app.config.settings import get_settings

settings = get_settings()


def l2_normalize(embedding: np.ndarray) -> np.ndarray:
    """
    L2-normalise an embedding vector so it lies on the unit hypersphere.

    Cosine similarity on normalised vectors reduces to a simple dot product,
    making comparison fast and numerically stable.

    Args:
        embedding: Raw embedding vector (any shape that reduces to 1-D).

    Returns:
        L2-normalised embedding of the same shape.
    """
    embedding = embedding.flatten().astype(np.float32)
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return embedding
    return embedding / norm


def cosine_similarity(
    embedding_a: np.ndarray,
    embedding_b: np.ndarray,
) -> float:
    """
    Compute cosine similarity between two embeddings.

    Both vectors are L2-normalised internally, so the caller does not
    need to pre-normalise them (though it is harmless to do so).

    Args:
        embedding_a: First embedding vector (512-dim).
        embedding_b: Second embedding vector (512-dim).

    Returns:
        Cosine similarity in the range [0.0, 1.0] (clipped to avoid
        floating-point values slightly outside this range).
    """
    a = l2_normalize(embedding_a)
    b = l2_normalize(embedding_b)
    similarity = float(np.dot(a, b))
    # Clamp to [0, 1] — numerical noise can produce values like 1.0000001
    return float(np.clip(similarity, 0.0, 1.0))


def cosine_distance(
    embedding_a: np.ndarray,
    embedding_b: np.ndarray,
) -> float:
    """
    Compute cosine distance (1 - cosine_similarity).

    Args:
        embedding_a: First embedding vector.
        embedding_b: Second embedding vector.

    Returns:
        Cosine distance in the range [0.0, 1.0].
    """
    return 1.0 - cosine_similarity(embedding_a, embedding_b)


def is_match(
    embedding_a: np.ndarray,
    embedding_b: np.ndarray,
    threshold: float | None = None,
) -> Tuple[bool, float, float]:
    """
    Determine whether two embeddings represent the same person.

    The threshold defaults to settings.face_match_threshold (from .env).
    Callers can override it for testing purposes.

    Args:
        embedding_a: Probe embedding (live capture).
        embedding_b: Gallery embedding (stored at registration).
        threshold:   Optional override for FACE_MATCH_THRESHOLD.

    Returns:
        Tuple of (matched: bool, similarity: float, distance: float).
    """
    t = threshold if threshold is not None else settings.face_match_threshold
    sim = cosine_similarity(embedding_a, embedding_b)
    dist = 1.0 - sim
    matched = sim >= t
    return matched, sim, dist


def average_embeddings(embeddings: List[np.ndarray]) -> np.ndarray:
    """
    Compute the element-wise mean of a list of embeddings, then
    L2-normalise the result.

    Used during registration to aggregate embeddings from multiple
    face images into one representative gallery vector.

    Args:
        embeddings: List of 512-dim L2-normalised embedding arrays.

    Returns:
        Single 512-dim L2-normalised embedding.

    Raises:
        ValueError: If the list is empty.
    """
    if not embeddings:
        raise ValueError("Cannot average an empty list of embeddings.")
    stacked = np.stack([e.flatten() for e in embeddings], axis=0)
    mean_emb = np.mean(stacked, axis=0)
    return l2_normalize(mean_emb)
