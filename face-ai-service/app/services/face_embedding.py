"""
Face Embedding Service.

Generates L2-normalised 512-dimensional ArcFace embeddings using the
InsightFace Buffalo_L model pack.

Design:
  - The FaceAnalysis model is injected — never instantiated internally.
  - Embeddings are NEVER logged or stored.
  - All processing happens on the in-memory aligned face crop.
"""

from __future__ import annotations

from typing import List

import numpy as np
from insightface.app import FaceAnalysis
from loguru import logger

from app.utils.similarity import l2_normalize


EMBEDDING_DIM = 512


class FaceEmbeddingService:
    """
    Extracts ArcFace embeddings from aligned face crops.
    """

    def __init__(self, model: FaceAnalysis) -> None:
        self._model = model

    def generate(self, face) -> np.ndarray:
        """
        Extract and L2-normalise the embedding from an InsightFace Face object.

        InsightFace populates the `embedding` attribute after a call to
        model.get().  This method retrieves and normalises that vector.

        Args:
            face: InsightFace Face object (must have .embedding attribute).

        Returns:
            512-dimensional L2-normalised numpy array (dtype float32).

        Raises:
            ValueError: If the face has no embedding.
            RuntimeError: If the embedding dimension is unexpected.
        """
        if face.embedding is None:
            raise ValueError(
                "Face object has no embedding. "
                "Ensure the Buffalo_L model pack is loaded with the recognition module."
            )

        raw: np.ndarray = face.embedding.flatten().astype(np.float32)

        if raw.shape[0] != EMBEDDING_DIM:
            raise RuntimeError(
                f"Unexpected embedding dimension: {raw.shape[0]}. "
                f"Expected {EMBEDDING_DIM}."
            )

        normalised = l2_normalize(raw)

        logger.bind(
            dim=EMBEDDING_DIM,
            norm=round(float(np.linalg.norm(normalised)), 6)
        ).debug("Embedding generated")

        return normalised

    def generate_from_image(self, img: np.ndarray) -> tuple[list, np.ndarray]:
        """
        Run full detection + embedding on a raw BGR image and return the
        primary face along with its embedding.

        Used when the caller only needs an embedding and doesn't require
        the intermediate detection result.

        Args:
            img: BGR image array.

        Returns:
            Tuple of (faces_list, embedding_array).

        Raises:
            ValueError: If no faces are detected.
            RuntimeError: If model inference fails.
        """
        try:
            faces = self._model.get(img)
        except Exception as exc:
            logger.bind(error=str(exc)).error("Embedding model inference error")
            raise RuntimeError(f"Embedding model inference failed: {exc}") from exc

        if not faces:
            raise ValueError("No face detected — cannot generate embedding.")

        # Pick the face with the highest detection confidence
        primary = max(faces, key=lambda f: float(f.det_score))
        embedding = self.generate(primary)
        return faces, embedding

    def to_list(self, embedding: np.ndarray) -> List[float]:
        """
        Convert a numpy embedding to a plain Python float list for JSON serialisation.

        Args:
            embedding: 512-dim float32 numpy array.

        Returns:
            List of 512 Python floats.
        """
        return embedding.tolist()

    def from_list(self, embedding_list: List[float]) -> np.ndarray:
        """
        Convert a JSON-decoded float list back to a numpy array.

        Args:
            embedding_list: 512-element list of floats.

        Returns:
            512-dim L2-normalised float32 numpy array.
        """
        arr = np.array(embedding_list, dtype=np.float32)
        return l2_normalize(arr)
