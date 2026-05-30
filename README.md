# 🏠 PropertAI
Real Estate AI Agent

A production-grade conversational AI backend for real estate search, built with FastAPI, Pinecone, LangChain, and Groq. Supports natural language queries, streaming responses, semantic caching, per-user chat history, and intelligent retrieval fallback.

---

## 📸 Demo

Three test scenarios showing the full pipeline in action:

| Run | Feature | Query |
|-----|---------|-------|
| 1 | Cold DB retrieval + FlashRank reranking | `Show me a house in Islamabad under 1.5 crore` |
| 2 | Semantic cache hit (different words, same intent) | `Can you find a good home in Islamabad for less than 1.5 crore?` |
| 3 | Superlative bypass router | `What is the most expensive property you have?` |

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────┐
│  Superlative Router │  ── "cheapest / most expensive" → price_extremes.json (instant)
└─────────────────────┘
    │ (normal query)
    ▼
┌─────────────────────┐
│  Semantic Cache     │  ── cosine similarity + filter fingerprint check
└─────────────────────┘
    │ (cache miss)
    ▼
┌─────────────────────┐
│ SelfQueryRetriever  │  ── LLM generates structured Pinecone filter
└─────────────────────┘
    │ (on failure)
    ▼
┌─────────────────────┐
│  Fallback Retriever │  ── Raw Pinecone query with price_numeric filter pushed inside DB
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│   Deduplication     │  ── Location + price key dedup
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  FlashRank Reranker │  ── Cross-encoder rescores top 20 → passes top 5 to LLM
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│   Groq LLM          │  ── Llama 3.3 70B streaming response
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│  SQLite History     │  ── Per-user session stored to disk
└─────────────────────┘
    │
    ▼
  Response (SSE stream)
```

---

## ✨ Features

### 1. Hybrid Retrieval with Automatic Fallback
The system first attempts a structured self-query using LangChain's `SelfQueryRetriever`, which asks the LLM to generate a Pinecone metadata filter (price range, location) from natural language. If that fails — which happens when the LLM generates unsupported syntax — it silently falls back to a raw Pinecone query with the price filter applied **inside** the database call, before the `top_k` cutoff. This matters: post-filtering on 5 results means cheap listings never appear as candidates at all.

### 2. Semantic Cache with Filter Fingerprinting
Every response is cached on disk using Python's `shelve` module and persists across server restarts. Cache lookups use NumPy cosine similarity against stored query embeddings — but with a critical addition: each entry is tagged with a **filter fingerprint** derived from city + price bucket + property type. Two queries that look 91% similar semantically (e.g. "house in Lahore under 2cr" vs "house in Islamabad under 1cr") will have different fingerprints and never share a cache hit.

### 3. FlashRank Cross-Encoder Reranking
Raw retrieval returns up to 20 candidate documents. Before any of them reach the LLM, FlashRank re-scores each one against the actual query using a cross-encoder model. Only the top 5 most relevant pass through. Smaller context window = better answers + lower token cost.

### 4. Superlative Bypass Router
Queries like "what's the most expensive property?" or "cheapest listing?" skip the entire RAG pipeline. At ingest time, the max and min priced properties are pre-computed and written to `price_extremes.json`. These queries are detected via keyword matching and answered directly from that file — zero latency, always accurate.

### 5. Per-User Chat History in SQLite
Every user gets their own isolated session stored in a local SQLite database (`chat_history.db`). The LLM receives the full conversation history on every turn, making it context-aware across the session. Sessions persist across server restarts.

### 6. LLM Failover
On startup, the system tries connecting to three Groq models in order (`llama-3.3-70b-versatile` → `llama-3.1-8b-instant` → `mixtral-8x7b-32768`). The first one that responds to a health check is used. If all fail, the server won't start.

### 7. Streaming Responses (SSE)
Both cache hits and live LLM responses are streamed token-by-token via Server-Sent Events. Cache hits emulate streaming at 15ms per word for a consistent UX.

---

## 📁 Project Structure

```
├── main.py              # FastAPI app — all endpoints, retrieval pipeline, cache
├── ingest.py            # One-time data ingestion script — parses CSV, upserts to Pinecone
├── raw_listings.csv     # Source dataset — 7,500 property listings across Pakistan
├── price_extremes.json  # Auto-generated at ingest time — stores max/min listings
├── semantic_cache.*     # Shelve files — persistent on-disk semantic cache
├── chat_history.db      # SQLite — per-user conversation history
└── .env                 # API keys (not committed)
```

---

## ⚙️ Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/yourusername/real-estate-ai-agent
cd real-estate-ai-agent
pip install -r requirements.txt
```

### 2. Create a `.env` file

```env
PINECONE_API_KEY=your_pinecone_key
GROQ_API_KEY=your_groq_key
```

### 3. Run data ingestion (first time only)

```bash
python ingest.py
```

This will:
- Parse and clean all 7,500 listings from the CSV
- Convert price strings (`PKR1.25 Crore`, `PKR75 Lakh`) to numeric integers
- Upsert all documents to Pinecone in batches of 100 with stable unique IDs
- Save `price_extremes.json` with the most/least expensive listings

### 4. Start the server

```bash
python main.py
```

Server runs at `http://localhost:8000`

---

## 🔌 API Endpoints

### `POST /chat`
Standard request-response chat.

```json
{
  "message": "Show me a house in Islamabad under 1.5 crore",
  "user_id": "user_123"
}
```

### `POST /stream_chat`
Streaming chat via Server-Sent Events. Same payload as above. Returns `data: <token>` lines ending with `data: [DONE]`.

---

## 🧪 Running the Test Suite

```bash
# Cold DB run — full retrieval pipeline
py test.py 1

# Semantic cache hit — different words, same intent
py test.py 2

# Superlative bypass — skips RAG entirely
py test.py 3
```

---

## 📦 Stack

| Layer | Technology |
|-------|-----------|
| API Framework | FastAPI + Uvicorn |
| LLM | Groq — Llama 3.3 70B |
| Vector Database | Pinecone |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Retrieval | LangChain SelfQueryRetriever + custom fallback |
| Reranking | FlashRank cross-encoder |
| Semantic Cache | NumPy cosine similarity + shelve |
| Chat History | SQLite via LangChain SQLChatMessageHistory |
| Streaming | FastAPI StreamingResponse (SSE) |

---

## 📊 Dataset

`raw_listings.csv` contains ~7,500 real estate listings across Pakistan including Lahore, Islamabad, Karachi, Rawalpindi and other cities. Each listing includes location, area, bedrooms, bathrooms, additional room features, and price.

Prices are stored in human-readable format (`PKR1.25 Crore`, `PKR75 Lakh`) and converted to plain integers at ingest time for metadata filtering.

---

## 🔮 Potential Improvements

- Add a `Beds` metadata filter for queries like "3 bedroom house"
- Replace shelve cache with Redis for concurrent access support
- Add a React or Next.js frontend
- Expand city coverage in the filter fingerprint
- Add a `/listings` endpoint to browse without natural language
