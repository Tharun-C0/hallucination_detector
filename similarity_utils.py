from typing import List
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class SimilarityManager:
    """
    Computes cosine similarity and representative response.
    """

    @staticmethod
    def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
        if embeddings is None or len(embeddings) == 0:
            raise ValueError("Embeddings are empty.")
        return cosine_similarity(embeddings)

    @staticmethod
    def compute_average_similarity(sim_matrix: np.ndarray) -> float:
        """
        Average off-diagonal similarity.
        """
        if sim_matrix.ndim != 2 or sim_matrix.shape[0] != sim_matrix.shape[1]:
            raise ValueError("Similarity matrix must be square.")

        n = sim_matrix.shape[0]
        if n <= 1:
            return 1.0

        mask = ~np.eye(n, dtype=bool)
        avg_sim = float(np.mean(sim_matrix[mask]))
        return max(0.0, min(1.0, avg_sim))

    @staticmethod
    def select_representative_response(responses: List[str], sim_matrix: np.ndarray) -> str:
        """
        Select response with highest mean similarity to others.
        """
        if not responses:
            return "No response available."

        n = len(responses)
        if n == 1:
            return responses[0]

        mask = ~np.eye(n, dtype=bool)
        row_means = []
        for i in range(n):
            row_vals = sim_matrix[i][mask[i]]
            row_means.append(np.mean(row_vals))

        best_index = int(np.argmax(row_means))
        return responses[best_index]