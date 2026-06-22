import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


class VisualizationManager:
    """
    Handles plotting for similarity, confidence, and entropy charts.
    """

    def __init__(self) -> None:
        sns.set_theme(style="whitegrid")

    @staticmethod
    def plot_similarity_heatmap(sim_df: pd.DataFrame):
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            sim_df,
            annot=True,
            fmt=".2f",
            cmap="YlGnBu",
            square=True,
            cbar=True,
            ax=ax,
        )
        ax.set_title("Similarity Heatmap")
        return fig

    @staticmethod
    def plot_confidence_bar(confidence: float):
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(["Confidence"], [confidence], color="#2ca02c")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Percentage")
        ax.set_title("Confidence Score")
        for i, v in enumerate([confidence]):
            ax.text(i, min(v + 2, 99), f"{v:.1f}%", ha="center")
        return fig

    @staticmethod
    def plot_entropy_bar(entropy: float):
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(["Entropy"], [entropy], color="#d62728")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.set_title("Semantic Entropy")
        for i, v in enumerate([entropy]):
            ax.text(i, min(v + 0.03, 0.98), f"{v:.3f}", ha="center")
        return fig