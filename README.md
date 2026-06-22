# Semantic Entropy Based Hallucination Detection for LLM Responses

A Python + Streamlit desktop application that estimates hallucination risk by measuring semantic consistency across multiple LLM-generated responses.

## 🚀 Features

- Accepts user question input
- Generates **5 responses** using **FLAN-T5** (Hugging Face Transformers)
- Computes sentence embeddings using **all-MiniLM-L6-v2**
- Builds cosine similarity matrix using **Scikit-Learn**
- Calculates:
  - Average similarity
  - Semantic entropy (`1 - average_similarity`)
  - Confidence (`(1 - entropy) * 100`)
  - Hallucination risk (LOW / MEDIUM / HIGH)
- Selects most representative final answer
- Visualizations:
  - Similarity heatmap
  - Confidence bar chart
  - Entropy bar chart
- Streamlit UI for local execution in VS Code

---

## 📁 Project Structure

```text
hallucination_detector/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   └── llm_generator.py
│
├── utils/
│   ├── embedding_utils.py
│   ├── similarity_utils.py
│   ├── entropy_utils.py
│   └── visualization_utils.py
│
├── data/
└── outputs/
```

---

## 🧠 Algorithm Flow

User Question  
↓  
Generate 5 Responses  
↓  
Sentence Embeddings  
↓  
Cosine Similarity Matrix  
↓  
Average Similarity  
↓  
Semantic Entropy  
↓  
Confidence Score  
↓  
Hallucination Risk Detection  
↓  
Final Answer

---

## ⚙️ Installation

1. Clone or create the project folder:
   ```bash
   mkdir hallucination_detector
   cd hallucination_detector
   ```

2. (Optional but recommended) Create virtual environment:
   ```bash
   python -m venv .venv
   ```

3. Activate virtual environment:

   - **Windows (PowerShell)**:
     ```powershell
     .venv\Scripts\Activate.ps1
     ```

   - **macOS/Linux**:
     ```bash
     source .venv/bin/activate
     ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`).

---

## ✅ Example Output

**Question:**  
Who invented the telephone?

**Generated Responses (sample):**
1. Alexander Graham Bell invented the telephone.
2. Bell is credited with inventing the telephone.
3. The telephone was invented by Alexander Graham Bell.
4. Bell patented the first practical telephone.
5. Alexander Graham Bell developed the telephone.

**Average Similarity:** 0.91  
**Entropy:** 0.09  
**Confidence:** 91%  
**Hallucination Risk:** LOW  
**Final Answer:** Alexander Graham Bell invented the telephone.

---

## 🛠 Notes for College Mini-Project

- Uses modular architecture with OOP design
- Includes exception handling for robustness
- Compatible with local VS Code setup
- Easy to extend with:
  - stronger LLMs (Mistral, Llama, etc.)
  - uncertainty calibration
  - retrieval grounding for factuality checks
  - export reports to PDF/CSV

