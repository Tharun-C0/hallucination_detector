import os
import traceback
from typing import List

import numpy as np
import pandas as pd
import streamlit as st

from models.llm_generator import LLMGenerator
from utils.embedding_utils import EmbeddingManager
from utils.similarity_utils import SimilarityManager
from utils.entropy_utils import EntropyManager
from utils.visualization_utils import VisualizationManager


# ----------------------------
# Streamlit page configuration
# ----------------------------
st.set_page_config(
    page_title="Semantic Entropy Hallucination Detector",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Semantic Entropy Based Hallucination Detection")
st.markdown(
    """
Analyze consistency across multiple LLM responses to estimate hallucination risk.
This app generates 5 answers, computes semantic similarity, entropy, confidence, and risk level.
"""
)

# ----------------------------
# Sidebar settings
# ----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    model_name = st.text_input("Hugging Face LLM", value="google/flan-t5-base")
    embedding_model_name = st.text_input(
        "Sentence Transformer", value="all-MiniLM-L6-v2"
    )
    num_responses = st.slider("Number of responses", 3, 8, 5)
    max_new_tokens = st.slider("Max new tokens", 32, 256, 96)
    temperature = st.slider("Temperature", 0.1, 1.5, 0.9, 0.1)
    top_p = st.slider("Top-p", 0.1, 1.0, 0.95, 0.05)

    st.markdown("---")
    st.caption("Tip: `flan-t5-base` is a good balance of speed and quality for local demos.")

# ----------------------------
# User Input
# ----------------------------
question = st.text_input("💬 Enter your question:", placeholder="Who invented the telephone?")

analyze_btn = st.button("🔍 Analyze", type="primary")

if "history" not in st.session_state:
    st.session_state.history = []

if analyze_btn:
    if not question or not question.strip():
        st.warning("Please enter a valid question.")
    else:
        try:
            with st.spinner("Loading models and analyzing..."):
                # Initialize managers (OOP design)
                llm = LLMGenerator(model_name=model_name)
                embedder = EmbeddingManager(model_name=embedding_model_name)
                similarity_mgr = SimilarityManager()
                entropy_mgr = EntropyManager()
                viz_mgr = VisualizationManager()

                # 1) Generate responses
                responses: List[str] = llm.generate_multiple_responses(
                    question=question.strip(),
                    n=num_responses,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )

                # 2) Embeddings
                embeddings = embedder.get_embeddings(responses)

                # 3) Similarity matrix
                sim_matrix = similarity_mgr.compute_similarity_matrix(embeddings)

                # 4) Average similarity
                avg_similarity = similarity_mgr.compute_average_similarity(sim_matrix)

                # 5) Entropy
                entropy_score = entropy_mgr.compute_semantic_entropy(avg_similarity)

                # 6) Confidence
                confidence_score = entropy_mgr.compute_confidence(entropy_score)

                # 7) Hallucination risk
                risk = entropy_mgr.classify_risk(entropy_score)

                # 8) Most representative answer
                final_answer = similarity_mgr.select_representative_response(
                    responses=responses, sim_matrix=sim_matrix
                )

                # Store output history
                st.session_state.history.append(
                    {
                        "question": question,
                        "responses": responses,
                        "avg_similarity": avg_similarity,
                        "entropy": entropy_score,
                        "confidence": confidence_score,
                        "risk": risk,
                        "final_answer": final_answer,
                    }
                )

            # ----------------------------
            # Display Results
            # ----------------------------
            st.subheader("📌 Analysis Results")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Average Similarity", f"{avg_similarity:.4f}")
            col2.metric("Entropy", f"{entropy_score:.4f}")
            col3.metric("Confidence", f"{confidence_score:.2f}%")

            risk_color = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}.get(risk, "gray")
            col4.markdown(
                f"**Hallucination Risk**  \n"
                f":{risk_color}[{risk}]"
            )

            st.markdown("### ❓ Question")
            st.write(question)

            st.markdown("### 🧾 Generated Responses")
            for i, resp in enumerate(responses, start=1):
                st.markdown(f"**{i}.** {resp}")

            st.markdown("### ✅ Final Representative Answer")
            st.success(final_answer)

            # Similarity matrix dataframe
            st.markdown("### 📊 Similarity Matrix")
            labels = [f"R{i}" for i in range(1, len(responses) + 1)]
            sim_df = pd.DataFrame(sim_matrix, index=labels, columns=labels)
            st.dataframe(sim_df.style.format("{:.4f}"), use_container_width=True)

            # Visualizations
            st.markdown("### 📉 Visualizations")
            vcol1, vcol2 = st.columns(2)

            with vcol1:
                st.pyplot(viz_mgr.plot_similarity_heatmap(sim_df), clear_figure=True)

            with vcol2:
                st.pyplot(viz_mgr.plot_confidence_bar(confidence_score), clear_figure=True)

            st.pyplot(viz_mgr.plot_entropy_bar(entropy_score), clear_figure=True)

            # Confidence gauge-like display (progress bar)
            st.markdown("### 🎯 Confidence Gauge")
            st.progress(min(max(confidence_score / 100.0, 0.0), 1.0))
            st.caption(f"Confidence: {confidence_score:.2f}%")

        except Exception as exc:
            st.error("An error occurred during analysis.")
            st.exception(exc)
            st.text(traceback.format_exc())

# ----------------------------
# Optional: History
# ----------------------------
if st.session_state.history:
    st.markdown("---")
    st.subheader("🕘 Recent Analyses")
    for idx, item in enumerate(reversed(st.session_state.history[-5:]), start=1):
        st.markdown(
            f"**{idx}.** {item['question']}  \n"
            f"- Risk: `{item['risk']}` | Confidence: `{item['confidence']:.2f}%` | Entropy: `{item['entropy']:.4f}`"
        )