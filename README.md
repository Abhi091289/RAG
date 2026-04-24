# 💊 Paracetamol RAG QA System
### Document Question Answering using LangChain + FAISS + Streamlit

---

## 🏗️ Architecture Overview

```
PDF Upload
    │
    ▼
PyPDFLoader ──► RecursiveCharacterTextSplitter (chunk_size=500, overlap=100)
                         │
                         ▼
              HuggingFaceEmbeddings (all-MiniLM-L6-v2)
                         │
                         ▼
                  FAISS Vector Store
                         │
              ┌──────────┴──────────┐
           Store                 Retrieve
                         │
                    User Query ──► similarity_search (Top-3)
                         │
                         ▼
                  Extracted Answer
                         │
                         ▼
                  Streamlit UI
```

---

## ⚙️ Step-by-Step Setup & Run Instructions

### Prerequisites
- Python 3.9 or above
- pip

---

### Step 1 — Clone / Unzip the project
```bash
unzip rag_project.zip
cd rag_project
```

---

### Step 2 — Create a virtual environment
```bash
python -m venv venv
```

Activate it:
- **Windows:**  `venv\Scripts\activate`
- **macOS/Linux:**  `source venv/bin/activate`

---

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

> ⚠️ First run may take a few minutes — it downloads the `all-MiniLM-L6-v2` model (~90 MB).

---

### Step 4 — Run the Streamlit app
```bash
streamlit run app.py
```

The app will open at: **http://localhost:8501**

---

### Step 5 — Use the App
1. **Upload PDF** — Click the file uploader and select `paracetamol.pdf` (included)
2. **Wait** for chunks and embeddings to be created (~10–20 seconds on first run)
3. **Select a sample question** or type your own
4. **Click "Get Answer"** — view the answer and top-3 retrieved chunks with similarity scores

---

## 📐 Chunking Strategy

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `chunk_size` | 500 | ~100 words per chunk. Enough context to contain a complete medical fact (e.g., dosage + side effect) without excessive noise. |
| `chunk_overlap` | 100 | 20% overlap ensures answers spanning two chunks are not missed. Critical for multi-sentence facts like overdose symptoms. |
| `separators` | `["\n\n", "\n", ". ", " ", ""]` | Tries to split on paragraphs first, then sentences, preserving semantic coherence. |

---

## 🧠 Embedding Concept

**Embeddings** are dense 384-dimensional numerical vectors produced by `all-MiniLM-L6-v2`.

- Each chunk is converted to a vector such that semantically similar text has **smaller cosine distance**.
- This enables semantic search: a query about *"liver damage"* retrieves chunks containing *"hepatotoxic"* even without exact keyword overlap.
- **Why necessary in RAG**: Without embeddings, retrieval would be keyword-only (TF-IDF). Embeddings allow the LLM to receive the *most relevant* context, dramatically improving answer quality.

---

## 🔄 Retrieval Process

1. User query is embedded using the same `all-MiniLM-L6-v2` model.
2. FAISS performs approximate nearest-neighbor search over all chunk vectors.
3. Top-3 chunks by cosine similarity are returned.
4. Chunks are passed as context → answer is extracted from the most relevant sentences.

---

## 📦 Project Structure

```
rag_project/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── paracetamol.pdf     # Source document (place here)
```

---

## ✅ Functional Checklist

- [x] Upload document (PDF)
- [x] Chunk document (RecursiveCharacterTextSplitter)
- [x] Create embeddings (HuggingFace all-MiniLM-L6-v2)
- [x] Store in FAISS vector database
- [x] Retrieve top-k documents
- [x] Generate / extract answer
- [x] Show output in Streamlit UI
- [x] **Bonus**: Display chunk similarity scores

---

## 🎓 Evaluation Map

| Criteria | Implementation |
|----------|---------------|
| Document Processing (15) | `PyPDFLoader` + `RecursiveCharacterTextSplitter` |
| Embedding Implementation (15) | `HuggingFaceEmbeddings` with `all-MiniLM-L6-v2` |
| Vector DB & Retrieval (20) | `FAISS.from_documents` + `similarity_search_with_score` |
| QA Chain (15) | Extractive QA from retrieved context |
| Streamlit UI (15) | Full UI with uploader, spinner, answer + chunks display |
| Explanation & Report (10) | README + inline sidebar explanations |
| Code Quality (10) | Modular, commented, session-state managed |
| **Bonus** (10) | Similarity scores displayed per chunk |
