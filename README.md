# rag_student_assistant

# Student Academic Performance RAG Assistant

A Retrieval-Augmented Generation (RAG) application built with **LangChain**, **FAISS**, **HuggingFace Embeddings**, and **Groq (Llama 3.1)** that answers natural-language questions about student academic records, rankings, and department statistics strictly from verified source data.

---

## Project Overview

Standard Large Language Models (LLMs) frequently struggle with arithmetic aggregation, relative ranking, and strict factual grounding when queried directly over raw JSON or tabular student records. 

This project solves that problem through a two-stage pipeline:
1. **Deterministic Metric Pre-Computation:** Raw student marks are processed in Python before indexing to calculate exact totals, percentages, overall class ranks, subject-specific ranks, subject toppers, and department averages.
2. **Grounded Semantic Retrieval & Generation:** Structured natural-language documents are generated from those computed metrics, embedded into a local FAISS vector index, and queried via a constrained Groq LLM chain (`temperature=0`) that refuses to guess or fabricate missing facts.

---

## Key Features

* **Automated Academic Analytics:** Computes total marks, average/percentage scores, overall student ranks, subject-wise ranks, subject toppers, and department-level averages dynamically from raw subject dictionaries.
* **Semantic Vector Search:** Converts structured records and aggregate summaries into LangChain `Document` objects indexed with `all-MiniLM-L6-v2` embeddings in **FAISS**.
* **Zero-Hallucination Prompting:** Enforces strict context-only answering (`temperature=0`) with an explicit fallback response (`"Not available in the data."`) whenever requested data is absent.
* **Low-Latency Inference:** Uses Groq's `llama-3.1-8b-instant` model for near-instantaneous query responses.

---

## Architecture & Workflow

```text
Raw Student Records (JSON/Dict)
       │
       ▼
[1. Data Aggregation Engine] ──► Computes Totals, Percentages, Overall Ranks,
       │                         Subject Ranks, Toppers & Dept Averages
       ▼
[2. Document Serialization]  ──► Formats records into structured LangChain Documents
       │
       ▼
[3. Embedding & Indexing]    ──► HuggingFace (all-MiniLM-L6-v2) + FAISS Vector Store
       │
       ▼
[4. Retrieval & Generation]  ──► Top-k (k=5) Retriever + Strict Prompt + Groq Llama 3.1

```

---

## Tech Stack

| Component | Technology | Purpose |
| --- | --- | --- |
| **Orchestration** | LangChain (`langchain-core`, `langchain-community`) | Prompt templates, document wrappers, and LCEL runnable chains |
| **LLM Inference** | Groq (`llama-3.1-8b-instant`) | Fast, deterministic response generation (`temperature=0`) |
| **Embeddings** | HuggingFace (`all-MiniLM-L6-v2`) | Dense vector representations of academic records |
| **Vector Store** | FAISS (`faiss-cpu`) | Local similarity search across student and summary documents |
| **Configuration** | `python-dotenv` | Secure environment variable management for API keys |

---

## Project Structure

```text
rag-student-assistant/
├── rag_student_assistant.py   # Main RAG pipeline and sample query runner
├── requirements.txt           # Python dependencies
├── .env                       # Local API key storage (excluded from Git)
├── .gitignore                 # Ignores .env, virtual environments, and cache files
└── README.md                  # Project documentation

```

---

## Getting Started

### 1. Clone the Repository

```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>

```

### 2. Create and Activate a Virtual Environment

* **Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1

```


* **macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate

```



### 3. Install Dependencies

```bash
pip install -r requirements.txt

```

### 4. Configure Environment Variables

Create a `.env` file in the root directory and add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here

```

### 5. Run the Assistant

```bash
python rag_student_assistant.py

```

---

## Sample Queries & Outputs

The script evaluates a benchmark set of analytical queries across individual performance, rankings, and department statistics:

* **Individual Metrics:** *"What is the average marks of Indhu?"*
* **Overall Rankings:** *"Who is rank 2?"*, *"What is the rank of Charan?"*
* **Subject-Level Rankings & Toppers:** *"What is the AI rank of Indhu?"*, *"Who is rank 1 in DBMS?"*, *"Who is the topper in OS?"*
* **Department Aggregations:** *"What is the average marks of CSE department?"*

---

## Future Improvements

* Load student records dynamically from CSV, Excel, or SQLite databases instead of in-memory dictionaries.
* Add metadata filtering (by department, semester, or register number) to improve retrieval precision on larger datasets.
* Build an interactive CLI or Streamlit web interface for ad-hoc user queries.
