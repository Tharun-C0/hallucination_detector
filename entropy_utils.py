class EntropyManager:
    """
    Computes semantic entropy, confidence, and risk class.
    """

    @staticmethod
    def compute_semantic_entropy(avg_similarity: float) -> float:
        # Required formula:
        # entropy = 1 - average_similarity
        entropy = 1.0 - avg_similarity
        return max(0.0, min(1.0, entropy))

    @staticmethod
    def compute_confidence(entropy: float) -> float:
        # Required formula:
        # confidence = (1 - entropy) * 100
        confidence = (1.0 - entropy) * 100.0
        return max(0.0, min(100.0, confidence))

    @staticmethod
    def classify_risk(entropy: float) -> str:
        # Required thresholds:
        # LOW if entropy < 0.15
        # MEDIUM if entropy < 0.30
        # HIGH otherwise
        if entropy < 0.15:
            return "LOW"
        elif entropy < 0.30:
            return "MEDIUM"
        return "HIGH"