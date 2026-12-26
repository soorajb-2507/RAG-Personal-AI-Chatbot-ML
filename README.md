# RAG-Based Personal AI Chatbot (Machine Learning & NLP)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-00599C)
![Sentence Transformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

A local, notebook-based **Retrieval-Augmented Generation (RAG)** chatbot built with Python. It indexes personal documents, retrieves the most relevant passages using semantic embeddings and **FAISS**, generates grounded answers with a local Hugging Face model (`google/flan-t5-small`), cites source files, and evaluates retrieval quality against a **TF-IDF** baseline.

> **Pure ML / NLP project** — runs entirely inside Jupyter Notebook with no frontend, web framework, or cloud API dependency.

---

## Pipeline Overview

```text
Indexing (Offline):
  Documents (.txt / .pdf / .docx)
    -> Text Cleaning (preserves stopwords for context)
    -> Sliding-Window Chunking (200 words, 35 overlap)
    -> Sentence Transformer Embeddings (all-MiniLM-L6-v2, 384-dim)
    -> FAISS Vector Index (IndexFlatIP, L2-normalized -> cosine similarity)

Querying (Online):
  User Question
    -> Query Embedding (all-MiniLM-L6-v2)
    -> FAISS Top-K Similarity Search
    -> Grounded Context Prompt (with similarity threshold check)
    -> Local Generator (google/flan-t5-small)
    -> Answer + Source Document Citations
```

---

## Project Structure

```text
RAG-Personal-AI-Chatbot-ML/
├── RAG_Personal_AI_Chatbot.ipynb   # Main notebook (24 sections, runnable end-to-end)
├── data/                           # Sample personal knowledge base documents
│   ├── notes.txt
│   ├── profile.txt
│   └── projects.txt
├── models/                         # Saved FAISS index and chunk metadata
│   ├── faiss_index.bin
│   └── chunks.pkl
├── requirements.txt                # Lightweight local Python dependencies
├── LICENSE                         # MIT License
└── README.md
```

---

## Key Features

- **Multi-format document loader:** Supports `.txt`, `.pdf` (`pypdf`), and `.docx` (`python-docx`) with error handling for missing folders and empty/unsupported files.
- **RAG-friendly text cleaning & chunking:** Removes noise while keeping stopwords and syntactic meaning; splits text into 200-word chunks with 35-word overlap and full source metadata.
- **Exploratory Data Analysis (EDA):** Pandas summary table and Matplotlib charts showing chunks per document and chunk length distribution.
- **Semantic vector search with FAISS:** Encodes text into normalized 384-dimensional vectors via `all-MiniLM-L6-v2` and saves/reloads the index from `models/`.
- **Grounded generation & source citations:** Uses a decoupled `LocalRAGGenerator` (`google/flan-t5-small`) with a similarity threshold (`0.20`) so out-of-domain questions are refused instead of hallucinated.
- **IR evaluation & baseline comparison:** Benchmarks **TF-IDF + Cosine Similarity** against **Sentence Transformer + FAISS** on 12 queries using Precision@3, Recall@3, Hit Rate@3, and MRR.
- **14-query test suite:** Covers direct facts, rephrased queries, cross-document questions, and unrelated queries.
- **Clean, beginner-friendly notebook:** Short plain-English explanations and comment-free code cells for easy reading and presentation.

---

## Sample Evaluation Results

### Knowledge Base Summary (Sample `data/`)

| Metric | Value |
| :--- | :---: |
| Documents Loaded | 3 (`notes.txt`, `profile.txt`, `projects.txt`) |
| Total Chunks | 10 (chunk size = 200 words, overlap = 35 words) |
| Embedding Model | `all-MiniLM-L6-v2` (384 dimensions, unit-normalized) |
| Total Corpus Words (across chunks) | 1,657 |
| Average Chunk Length | 165.70 ± 57.46 words (min: 47, max: 200) |

### Retrieval Benchmark (12 Queries, K = 3)

| Retrieval Model | Precision@3 | Recall@3* | Hit Rate@3 | MRR |
| :--- | :---: | :---: | :---: | :---: |
| Baseline: TF-IDF + Cosine Similarity | 0.6111 | 1.8333 | 1.0000 | 1.0000 |
| Sentence Transformer (`all-MiniLM-L6-v2`) + FAISS | 0.5833 | 1.7500 | 1.0000 | 1.0000 |

*\*Note: Multiple chunks from the same expected source document are counted separately in the notebook's current `Recall@3` calculation, which is why values exceed `1.0`.*

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/soorajb-2507/RAG-Personal-AI-Chatbot-ML.git
cd RAG-Personal-AI-Chatbot-ML
```

### 2. Create a virtual environment & install dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Add your documents (optional)

Place your own `.txt`, `.pdf`, or `.docx` files inside the `data/` folder to query your personal knowledge base.

### 4. Run the notebook

```bash
jupyter notebook RAG_Personal_AI_Chatbot.ipynb
```

Select **Kernel → Restart & Run All** to run the full pipeline from document loading through evaluation and testing.

*(The first run downloads `all-MiniLM-L6-v2` and `google/flan-t5-small` from Hugging Face and caches them locally.)*

---

## Notebook Sections

1. Problem Statement & Project Objective
2. What is RAG? & System Architecture
3. Library Imports & Setup
4. Document Loading, Text Cleaning & Chunking
5. Exploratory Data Analysis (EDA) & Plots
6. Embeddings (`all-MiniLM-L6-v2`) & FAISS Indexing
7. Query Processing & Similarity Search
8. Context Construction, Generation (`flan-t5-small`) & Complete Pipeline
9. Interactive Chat Demo & 14-Query Test Suite
10. IR Evaluation Metrics, TF-IDF vs FAISS Comparison & Chart
11. Model Persistence, Error Handling, Limitations & Conclusion

---

## Tech Stack

- **Data & Visualization:** Pandas, NumPy, Matplotlib, SciPy
- **NLP & ML:** Scikit-learn (TF-IDF, Cosine Similarity), NLTK, Sentence Transformers, Transformers, PyTorch
- **Vector Search:** FAISS (`faiss-cpu`)
- **Document Parsing:** `pypdf`, `python-docx`
- **Environment:** Jupyter Notebook / IPython

---

## License

This project is licensed under the [MIT License](LICENSE).
