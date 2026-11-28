# 📚 CloudOps RAG Knowledge Assistant (Streamlit)

Answers questions **only** from your own documents (PDF, DOCX, TXT/MD, CSV) and cites the source file and page/row/line/paragraph.

**Pipeline:** 4 file types → loaders → chunk (800 chars, 100 overlap) + embed (all-MiniLM-L6-v2) → persistent ChromaDB → top-k retrieval with similarity threshold → context-only system prompt (Groq) → banned-word filter (question + answer) → Streamlit.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `rag_core.py` | Loaders, chunking, ChromaDB, retrieval, prompt, banned words |
| `banned_words.txt` | One word/phrase per line |
| `sample_docs/` | One sample PDF, DOCX, TXT and CSV |
| `requirements.txt` | Dependencies |

## Run locally
```
pip install -r requirements.txt
mkdir -p .streamlit && cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then put your real key in it
streamlit run app.py
```

## Deploy free on Streamlit Community Cloud
1. Push this folder to a **public GitHub repo** (do NOT commit `.streamlit/secrets.toml`).
2. share.streamlit.io → **Create app** → pick the repo, branch `main`, main file `app.py`.
3. **Advanced settings → Secrets**: `GROQ_API_KEY = "gsk_..."`
4. Deploy. The first start downloads the embedding model (~1–2 min).

The disk is temporary: re-ingest your own files after a restart (samples reload automatically).

## Tests
`python test_streamlit.py` (uses a stand-in embedder, no model download).
