# Agentic RAG System

A production-grade **Retrieval-Augmented Generation** system with an agentic pipeline.  
Documents are chunked, embedded, and stored in a vector database. Queries pass through a multi-agent pipeline (decompose → retrieve → evaluate → synthesize → verify) with deterministic grounding checks.

## Architecture

```
User Query
    │
    ▼
QueryDecomposer  ──→  LLM breaks query into sub-queries
    │
    ▼
ChromaRetriever  ──→  Semantic search (no LLM, deterministic)
    │
    ▼
RelevanceEvaluator ─→  Distance filter + LLM relevance scoring
    │
    ▼
AnswerSynthesizer ──→  LLM generates answer from grounded context
    │
    ▼
LLMVerifier  ────────→  Deterministic lexical overlap + LLM verification
```

| Component | Technology |
|---|---|
| Vector DB | ChromaDB (persistent, on-disk) |
| Embeddings | `all-MiniLM-L6-v2` via SentenceTransformers |
| LLM | OpenRouter (any OpenAI-compatible model) |
| Web Framework | Flask |
| Frontend | Vanilla HTML/CSS/JS |

## Project Structure

```
searchOpti/
├── config.py                  # Centralized configuration
├── ingest.py                  # Document loading, chunking, indexing
├── orchestrator.py            # CLI pipeline runner
├── app.py                     # Flask web server
├── requirements.txt
├── .env                       # API keys (not committed)
├── agents/
│   ├── interfaces.py          # Abstract base classes for all agents
│   ├── llm_service.py         # OpenRouter LLM + Placeholder fallback
│   ├── query_decomposer.py    # Breaks queries into sub-queries
│   ├── retriever.py           # ChromaDB vector search
│   ├── relevance_evaluator.py # Distance + LLM chunk filtering
│   └── synthesizer_verifier.py# Answer generation + grounding check
├── data/
│   ├── raw/                   # Source documents (PDF, TXT, MD)
│   └── chroma_db/             # Persistent vector database
├── templates/
│   └── index.html             # Web UI
└── static/
    ├── style.css
    └── script.js
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Sujan-0538/searchOpti.git
cd searchOpti
```

### 2. Create and activate a virtual environment

**On Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

**On macOS and Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API key

Copy the example environment file:
**On Windows:**
```cmd
copy .env.example .env
```
**On macOS/Linux:**
```bash
cp .env.example .env
```

Edit the `.env` file in the project root to add your API key:
```env
OPENROUTER_API_KEY=sk-or-v1-your-key-here
OPENROUTER_MODEL=mistralai/mistral-7b-instruct
```

Get your API key from [openrouter.ai](https://openrouter.ai/).

> **Note:** The system works without an API key using a `PlaceholderLLM` (returns canned responses). Useful for testing the pipeline without spending tokens.

### 5. Add documents

Place your PDF, TXT, or MD files in `data/raw/`:

**On Windows:**
```cmd
mkdir data\raw
copy your-document.pdf data\raw\
```

**On macOS/Linux:**
```bash
mkdir -p data/raw
cp your-document.pdf data/raw/
```

### 6. Run ingestion

**On Windows:**
```cmd
python ingest.py
```

**On macOS/Linux:**
```bash
python3 ingest.py
```

This reads all files from `data/raw/`, chunks them (500 words, 50-word overlap), generates embeddings, and stores them in ChromaDB at `data/chroma_db/`.

## Usage

### Web App (recommended)

**On Windows:**
```cmd
python app.py
```

**On macOS/Linux:**
```bash
python3 app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

**Features:**
- Type a query → see each agent's work in real-time
- Upload documents via drag-and-drop (auto re-indexes)
- Delete documents from the sidebar (auto rebuilds index)

### CLI

**On Windows:**
```cmd
python orchestrator.py "What is the Apollo program?"
```

**On macOS/Linux:**
```bash
python3 orchestrator.py "What is the Apollo program?"
```

### Inspect the database

**On Windows:**
```cmd
python -c "import chromadb; from config import CHROMA_DB_DIR, COLLECTION_NAME; client = chromadb.PersistentClient(path=CHROMA_DB_DIR); col = client.get_collection(COLLECTION_NAME); print(f'Total chunks: {col.count()}'); data = col.get(include=['documents', 'metadatas']); [(print(f'[{i}] {meta[\"source\"]} chunk={meta[\"chunk_index\"]}  {doc[:80]}...')) for i, (doc, meta) in enumerate(zip(data['documents'], data['metadatas']))]"
```

**On macOS/Linux:**
```bash
python3 -c "
import chromadb
from config import CHROMA_DB_DIR, COLLECTION_NAME

client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
col = client.get_collection(COLLECTION_NAME)
print(f'Total chunks: {col.count()}')

data = col.get(include=['documents', 'metadatas'])
for i, (doc, meta) in enumerate(zip(data['documents'], data['metadatas'])):
    print(f'[{i}] {meta[\"source\"]} chunk={meta[\"chunk_index\"]}  {doc[:80]}...')
"
```

## How Re-indexing Works

The system uses a **rebuild-on-change** strategy:

1. On upload or delete, the entire ChromaDB collection is **cleared**
2. All remaining files in `data/raw/` are re-ingested
3. Chunk IDs are **deterministic** (SHA-256 of `source + chunk_index + text`)
4. This guarantees: no duplicates, no orphaned vectors, no stale data

## Configuration

All tunable parameters are in [`config.py`](config.py):

| Parameter | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | SentenceTransformers model |
| `CHUNK_SIZE_WORDS` | `500` | Words per chunk |
| `CHUNK_OVERLAP_WORDS` | `50` | Overlap between chunks |
| `DEFAULT_TOP_K` | `3` | Chunks retrieved per sub-query |
| `DISTANCE_THRESHOLD` | `1.5` | L2 distance cutoff for relevance |
| `GROUNDING_OVERLAP_THRESHOLD` | `0.3` | Minimum word overlap ratio for grounding |
| `LLM_TEMPERATURE` | `0.3` | LLM generation temperature |
| `LLM_MAX_TOKENS` | `1024` | Max tokens per LLM response |

## Known Limitations

- **No auth/rate-limiting** on the Flask API
- **No streaming tokens** — LLM calls block, then stream step-by-step
- **No concurrency protection** — single-threaded Flask dev server
- **Grounding check is lexical** — word overlap, not semantic similarity
- **Full rebuild on every change** — acceptable for small-to-medium corpora, not for thousands of files
