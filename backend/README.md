# cNarmada Backend (Flask RAG API)

## Local setup

```bash
cd backend
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env .env
# Edit .env and set GROQ_API_KEY (get a free key at https://console.groq.com)
```

Put your report files (PDF/DOCX/TXT) into `data/reports/` — the ZIP of 30 reports you provided is
already extracted there. Then build the index:

```bash
python -m rag.ingest
```

This downloads the small embedding model on first run (~130MB, cached afterwards) and indexes
every report. You'll see progress per file. Re-run this command any time you add, remove, or
change a report — only new/changed files are re-processed.

Start the API:

```bash
python app.py
# or, closer to production:
gunicorn wsgi:app --workers 1 --threads 4 --bind 0.0.0.0:5000
```

The API is now live at `http://localhost:5000`.

## Adding new reports later

You have two options, and can use either at any time:

**Option A — Git-based (recommended, zero extra infrastructure)**
1. Drop the new PDF/DOCX/TXT into `backend/data/reports/`.
2. Commit and push.
3. Render's build step automatically runs `python -m rag.ingest`, which indexes only the new
   file(s) and redeploys.

**Option B — Admin upload endpoint (no redeploy needed)**
Set `ADMIN_TOKEN` in your environment to any secret string, then:
```bash
curl -X POST https://your-backend.onrender.com/api/admin/upload \
  -H "X-Admin-Token: your_secret" \
  -F "file=@/path/to/new-report.pdf"
```
This indexes the file immediately. Note: on Render's **free** tier, disk is not guaranteed to
survive every restart/redeploy, so for permanence also commit the same file via Option A. On a
paid Render plan with a persistent disk attached, Option B alone is durable.

## Configuration

All settings are environment variables — see `.env.example` for the full list and defaults.
Key ones:

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | Primary provider: `gemini` (default) \| `groq` \| `openai` \| `ollama` |
| `LLM_FALLBACK_PROVIDERS` | Comma-separated providers to try, in order, if the primary fails (rate limit, outage, timeout). Default `groq`. Providers without an API key set are skipped automatically. |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | Required if `gemini` is anywhere in the chain |
| `GROQ_API_KEY` / `GROQ_MODEL` | Required if `groq` is anywhere in the chain |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | Required if `openai` is anywhere in the chain |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | Used if `ollama` is anywhere in the chain (self-hosted, no key needed) |
| `LLM_TIMEOUT_SECONDS` | Per-provider request timeout before moving to the next in the chain (default 30s) |
| `EMBEDDING_PROVIDER` | `fastembed` (default, free, local) \| `openai` \| `gemini` |
| `TOP_K` | How many chunks to retrieve per question (default 5) |
| `MIN_SIMILARITY` | Similarity floor below which the app says "not found" instead of guessing (default 0.25) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Chunking granularity in characters |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins |
| `ADMIN_TOKEN` | Enables `/api/admin/upload` when set; leave blank to disable |

### How the fallback chain works

Every chat request tries `LLM_PROVIDER` first. If that call throws for any reason — a rate limit,
an outage, a timeout, a deprecated model name — it automatically retries with the next provider in
`LLM_FALLBACK_PROVIDERS`, and so on, before finally returning an error. Providers with no API key
configured are skipped rather than attempted. This lives in `rag/llm.py` and needs no code changes
to reconfigure — just edit the env vars:

```bash
LLM_PROVIDER=gemini
LLM_FALLBACK_PROVIDERS=groq,openai
```

tries Gemini → Groq → OpenAI, in that order, stopping at the first one that succeeds.

## Project structure

```
backend/
├── app.py                # Flask app factory
├── wsgi.py                # gunicorn entrypoint
├── config.py              # env-driven configuration
├── requirements.txt
├── rag/
│   ├── loaders.py         # PDF/DOCX/TXT → page-level text
│   ├── chunking.py        # page text → overlapping chunks
│   ├── embeddings.py      # fastembed / OpenAI / Gemini embedding providers
│   ├── vectorstore.py     # FAISS index + metadata + incremental manifest
│   ├── llm.py              # Groq / OpenAI / Gemini / Ollama chat completion
│   ├── pipeline.py        # retrieval + grounded generation + citations
│   └── ingest.py          # CLI: index reports (incremental or full rebuild)
├── routes/
│   ├── health.py          # GET /api/health
│   ├── chat.py             # POST /api/chat
│   ├── documents.py       # GET /api/documents, /api/documents/<file>, /api/search
│   └── upload.py           # POST /api/admin/upload (optional)
└── data/
    ├── reports/            # source report files (PDF/DOCX/TXT)
    └── index/              # generated FAISS index + metadata (git-ignored)
```

See [`../API.md`](../API.md) for the full API reference.
