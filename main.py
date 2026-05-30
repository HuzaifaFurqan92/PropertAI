from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from dotenv import load_dotenv
import asyncio
import uvicorn
import json

# LangChain / Community Imports
from langchain_community.query_constructors.pinecone import PineconeTranslator
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain_community.chat_message_histories import SQLChatMessageHistory

# Contextual Compression & FlashRank Imports
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank

# LCEL Pipeline Imports
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from fastapi.responses import StreamingResponse

# 1. Load Environment Variables
load_dotenv()

import shelve
import numpy as np

class LocalSemanticCache:
    def __init__(self, embedding_model, threshold=0.92, db_path="semantic_cache"):
        self.embedding_model = embedding_model
        self.threshold = threshold
        self.db_path = db_path

    def _load(self):
        with shelve.open(self.db_path) as db:
            return list(db.values())

    def _filter_fingerprint(self, query: str) -> str:
        """Extracts a deterministic hash from hard filters in the query."""
        import re, hashlib
        q = query.lower()
        city_map = ["islamabad", "lahore", "karachi", "rawalpindi", "peshawar", "quetta"]
        city = next((c for c in city_map if c in q), "any")

        price_limit = extract_price_limit(query)
        price_bucket = (price_limit // 5_000_000) if price_limit else -1  # bucket per 50 lakh

        prop_types = ["house", "flat", "plot", "apartment", "villa"]
        prop = next((p for p in prop_types if p in q), "any")

        key = f"{city}|{price_bucket}|{prop}"
        return hashlib.md5(key.encode()).hexdigest()[:8]

    def lookup(self, current_query: str):
        storage = self._load()
        if not storage:
            return None

        current_vector = self.embedding_model.embed_query(current_query)
        current_fp = self._filter_fingerprint(current_query)   # ← NEW

        best_score, matched_response = -1, None
        for item in storage:
            # ← NEW: skip entries with mismatched filter fingerprint
            if item.get("filter_fp") != current_fp:
                continue
            dot = np.dot(current_vector, item["vector"])
            sim = dot / (np.linalg.norm(current_vector) * np.linalg.norm(item["vector"]) + 1e-10)
            if sim > best_score:
                best_score, matched_response = sim, item["response"]

        if best_score > self.threshold:
            print(f"⚡ Cache Hit! Similarity: {best_score:.4f}")
            return matched_response
        print(f"⚡ Cache Miss. Best: {best_score:.4f}")
        return None

    def update(self, query: str, full_response: str):
        if not full_response or "[STREAM_ERROR" in full_response:
            return
        vector = self.embedding_model.embed_query(query)
        fp = self._filter_fingerprint(query)   # ← NEW
        with shelve.open(self.db_path) as db:
            db[query] = {
                "query": query,
                "vector": vector,
                "response": full_response,
                
                "filter_fp": fp     # ← NEW
            }
        print(f"💾 Cache Updated for: '{query}'")
          
        
# --- HELPERS ---
def is_superlative_query(message: str) -> str | None:
    """Detects superlative intent. Returns 'max', 'min', or None."""
    message_lower = message.lower()
    max_keywords = [
        "most expensive", "highest price", "priciest", 
        "costliest", "most costly", "maximum price",
        "highest value", "top price"
    ]
    min_keywords = [
        "cheapest", "least expensive", "lowest price",
        "most affordable", "minimum price", "budget",
        "lowest value", "most cheap"
    ]
    for kw in max_keywords:
        if kw in message_lower:
            return "max"
    for kw in min_keywords:
        if kw in message_lower:
            return "min"
    return None


def get_extreme_property(direction: str) -> str:
    """Reads pre-computed extremes from JSON. Always 100% accurate."""
    try:
        with open("price_extremes.json", "r") as f:
            extremes = json.load(f)
    except FileNotFoundError:
        return "Price data not available. Please contact support."
    
    top = extremes.get(direction)
    if not top:
        return "I couldn't find that listing."
    
    price = top.get("price_numeric", 0)
    if price >= 10_000_000:
        price_str = f"PKR {price / 10_000_000:.1f} Crore"
    elif price >= 100_000:
        price_str = f"PKR {price / 100_000:.1f} Lakh"
    else:
        price_str = f"PKR {price:,}"
    
    label = "most expensive" if direction == "max" else "cheapest"
    return (
        f"The {label} property I have is located at "
        f"{top.get('Location', 'N/A')}, "
        f"priced at {price_str}. "
        f"Area: {top.get('Area', 'N/A')}, "
        f"Beds: {top.get('Beds', 'N/A')}, "
        f"Baths: {top.get('Baths', 'N/A')}."
    )


def get_memory_for_database(user_id: str):
    return SQLChatMessageHistory(
        session_id=user_id,
        connection_string="sqlite:///chat_history.db"
    )


def format_docs(docs) -> str:
    """Converts reranked LangChain documents into a single prompt string."""
    print(f"\n⚡ [FlashRank Active] Handing {len(docs)} reranked docs to LLM:")
    for i, doc in enumerate(docs):
        # Prints the first 80 characters of each document in its new sorted order
        print(f"  Rank {i+1}: {doc.page_content[:80]}...") 
    print("-" * 50)
    
    return "\n.\n".join([doc.page_content for doc in docs])


# --- APP INITIALIZATION ---
app = FastAPI(title="AI Agency Backend", version="1.0.0")
GROQ_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"]

def get_llm():
    for model_name in GROQ_MODELS:
        try:
            llm = ChatGroq(
                model=model_name,
                temperature=0.7,
                groq_api_key=os.getenv("GROQ_API_KEY"),
                streaming=True 
            )
            llm.invoke("Health check") 
            print(f"✓ Connected to: {model_name}")
            return llm
        except Exception as e:
            print(f"✗ {model_name} failed: {str(e)[:50]}")
            continue
    raise RuntimeError("All models failed.")

print("Initializing AI components...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_store = PineconeVectorStore(
    index_name="real-estate-listings", 
    embedding=embeddings,
)
llm = get_llm()

# --- INITIALIZE FLASH-RANK ENGINE ---
# Initialize your compressor matching the exact class name
# Initialize our semantic memory layer passing your active HuggingFace Embeddings model
semantic_cache = LocalSemanticCache(embedding_model=embeddings, threshold=0.85)
compressor = FlashrankRerank(top_n=5)

# --- PROMPT TEMPLATE ---
QA_CHAIN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a professional real estate agent. Use the context and chat history to answer. If you don't know the answer, say you don't have that listing.\nContext:\n{context}"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

metadata_field_info = [
    AttributeInfo(
        name="price_numeric",
        description="""The total price of the property in PKR as a numeric integer.
        Examples: 1 Crore = 10000000, 2.5 Crore = 25000000, 50 Lakh = 5000000.
        Use for price range filters: 'under X', 'below X', 'less than X', 'between X and Y'.
        IMPORTANT: Always compare as an integer. Do NOT use for superlatives.""",
        type="float",
    ),
    AttributeInfo(
    name="Location",
    description="""Full address string. Examples: 'Bani Gala, Islamabad, Islamabad Capital', 
    'DHA Defence, Lahore, Punjab'. Use eq comparator with the city name only, 
    e.g. eq('Location', 'Islamabad') for Islamabad queries.""",
    type="string",
),
]

# --- RETRIEVAL NETWORK WITH COMPRESSION ---
# 1. Base SelfQueryRetriever fetches a wide net of matches (k=5)
base_retriever = SelfQueryRetriever.from_llm(
    llm,
    vector_store,
    "Property listings",
    metadata_field_info,
    translator=PineconeTranslator(),
    search_kwargs={"k": 8},   # wider net to compensate
    verbose=True,
    enable_limit=False,       # prevent LLM from adding a k limit
)


# 2. Standby fallback retriever if metadata rules are too narrow
fallback_similarity_retriever = vector_store.as_retriever(search_kwargs={"k": 5})

def deduplicate_docs(docs: list) -> list:
    seen = set()
    unique = []
    for doc in docs:
        # Use location + price as a stable identity key
        key = (
            doc.metadata.get("Location", ""),
            doc.metadata.get("price_numeric", 0)
        )
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    print(f"🧹 Dedup: {len(docs)} → {len(unique)} docs")
    return unique

def extract_city(query: str) -> str | None:
    cities = ["islamabad", "lahore", "karachi", "rawalpindi", "peshawar", "quetta"]
    q = query.lower()
    return next((c.capitalize() for c in cities if c in q), None)

def smart_fallback_retrieval(query: str) -> list:
    print(f"\n🔍 Attempting Structured Self-Query for: '{query}'")
    try:
        docs = base_retriever.invoke(query)
    except Exception as e:
        print(f"❌ SelfQueryRetriever failed: {e}")
        docs = []

    

    if not docs:
        print("⚠️ Activating fallback with Pinecone metadata filter...")

        price_limit = extract_price_limit(query)
        city = extract_city(query)

        pinecone_filter = {}
        if price_limit:
            pinecone_filter["price_numeric"] = {"$lte": float(price_limit)}

        if pinecone_filter:
            # Filter applied INSIDE Pinecone — before top_k cutoff
            query_vector = embeddings.embed_query(query)
            raw_results = vector_store._index.query(
                vector=query_vector,
                top_k=20,
                include_metadata=True,
                filter=pinecone_filter
            )
            from langchain_core.documents import Document
            docs = [
                Document(
                    page_content=m["metadata"].get("text", m["metadata"].get("combined_text", "")),
                    metadata=m["metadata"]
                )
                for m in raw_results["matches"]
            ]
            # City post-filter in Python (Pinecone $contains not on all plans)
            if city:
                filtered = [d for d in docs if city.lower() in d.metadata.get("Location", "").lower()]
                docs = filtered if filtered else docs  # don't wipe if city filter too strict
            print(f"💰 Pinecone filter returned {len(docs)} docs")

        else:
            # No price filter — plain similarity fallback + city post-filter
            docs = fallback_similarity_retriever.invoke(query)
            if city:
                filtered = [d for d in docs if city.lower() in d.metadata.get("Location", "").lower()]
                docs = filtered if filtered else docs

    return deduplicate_docs(docs)


def extract_price_limit(query: str) -> int | None:
    """Rough heuristic: detect 'under X crore/lakh' in query."""
    import re
    query_lower = query.lower()
    crore = re.search(r'(?:under|below|less than|within)\s*([\d.]+)\s*crore', query_lower)
    lakh  = re.search(r'(?:under|below|less than|within)\s*([\d.]+)\s*lakh',  query_lower)
    if crore:
        return int(float(crore.group(1)) * 10_000_000)
    if lakh:
        return int(float(lakh.group(1)) * 100_000)
    return None

# 3. Use FlashRank to filter the surviving candidate list down to the absolute top 3
retriever = ContextualCompressionRetriever(
    base_compressor=compressor, 
    base_retriever=RunnableLambda(smart_fallback_retrieval)
)



# --- LCEL RAG CHAIN ---
rag_chain = (
    {
        "context": (lambda x: x["question"]) | retriever | RunnableLambda(format_docs),
        "question": lambda x: x["question"],
        "chat_history": lambda x: x["chat_history"]   
    }
    | QA_CHAIN_PROMPT
    | llm
    | StrOutputParser()
)

class ChatQuery(BaseModel):
    message: str
    user_id: str = "guest"

@app.get("/")
async def root():
    return {"status": "online"}

@app.post("/chat")
async def chat_regular(query: ChatQuery):
    try:
        # --- SUPERLATIVE BYPASS ---
        superlative = is_superlative_query(query.message)
        if superlative:
            answer = get_extreme_property(superlative)
            return {"success": True, "response": answer}
        
        # --- NORMAL FLOW WITH SEMANTIC CACHING ---
        history_db = get_memory_for_database(query.user_id)
        saved_messages = history_db.messages
        
        # Line 1: Check the cache first
        cached_answer = semantic_cache.lookup(query.message)
        if cached_answer:
            # Cache Hit: Update standard DB logs and return instantly
            history_db.add_user_message(query.message)
            history_db.add_ai_message(cached_answer)
            return {"success": True, "response": cached_answer}
            
        # Line 2: Cache Miss: Run the full vector-search and LLM pipeline
        response_text = rag_chain.invoke({
            "question": query.message,
            "chat_history": saved_messages
        })
        
        # Line 3: Save history and feed the cache for next time
        history_db.add_user_message(query.message)
        history_db.add_ai_message(response_text)
        
        semantic_cache.update(query.message, response_text)
        
        return {"success": True, "response": response_text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
# Run this once to inspect your actual stored metadata types


# --- ENDPOINT 2: STREAMING CHAT ---
@app.post("/stream_chat")
async def chat_streaming(query: ChatQuery):
    try:
        # --- SUPERLATIVE BYPASS (SSE COMPLIANT) ---
        superlative = is_superlative_query(query.message)
        if superlative:
            answer = get_extreme_property(superlative)
            async def generate_static():
                yield f"data: {answer}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(generate_static(), media_type="text/event-stream")
        
        # --- NORMAL STREAMING FLOW WITH SEMANTIC CACHING ---
        history_db = get_memory_for_database(query.user_id)
        saved_messages = history_db.messages

        # Line 1: Check semantic similarity of the message
        cached_answer = semantic_cache.lookup(query.message)
        
        if cached_answer:
            # 🎯 CACHE HIT SCHEMA: Emulate an ultra-fast streaming output
            async def generate_cached():
                # We split by space to emulate token-by-token or word-by-word streaming
                for word in cached_answer.split(" "):
                    if word:
                        yield f"data: {word} \n\n"
                        await asyncio.sleep(0.015) # Quick emulated streaming pace
                
                yield "data: [DONE]\n\n"
                
                # Commit the interaction back into the SQL chat history
                history_db.add_user_message(query.message)
                history_db.add_ai_message(cached_answer)
                
            return StreamingResponse(generate_cached(), media_type="text/event-stream")

        # ❄️ CACHE MISS SCHEMA: Invoke live pipeline processing
        async def generate():
            try:
                full_reply = ""
                async for token in rag_chain.astream({
                    "question": query.message,
                    "chat_history": saved_messages
                }):
                    if token:
                        full_reply += token
                        yield f"data: {token}\n\n"
                        await asyncio.sleep(0.01)
                
                yield "data: [DONE]\n\n"  
                
                # Append standard historical context items
                history_db.add_user_message(query.message)
                history_db.add_ai_message(full_reply)
                
                # Line 2: Populate cache record with the fully assembled stream reply
                semantic_cache.update(query.message, full_reply)
                    
            except Exception as e:
                yield f"data: [STREAM_ERROR: {str(e)}]\n\n"
        
        return StreamingResponse(generate(), media_type="text/event-stream")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/debug/price")
async def debug_price(city: str = "Islamabad", max_price: int = 15000000):
    test_vector = embeddings.embed_query(f"house in {city}")
    result = vector_store._index.query(
        vector=test_vector,
        top_k=10,
        include_metadata=True,
        filter={"Location": {"$eq": city}}
    )
    matches = []
    for m in result["matches"]:
        meta = m["metadata"]
        matches.append({
            "score": round(m["score"], 4),
            "location": meta.get("Location"),
            "price_numeric": meta.get("price_numeric"),
            "under_budget": meta.get("price_numeric", 9e9) <= max_price
        })
    return {"matches": matches}

@app.get("/debug/locations")
async def debug_locations():
    test_vector = embeddings.embed_query("house property")
    result = vector_store._index.query(
        vector=test_vector,
        top_k=50,
        include_metadata=True
    )
    locations = {}
    for m in result["matches"]:
        loc = m["metadata"].get("Location", "MISSING")
        price = m["metadata"].get("price_numeric", "MISSING")
        if loc not in locations:
            locations[loc] = []
        locations[loc].append(price)
    return {"unique_locations": {k: sorted(v) for k, v in locations.items()}}

@app.get("/debug/islamabad")
async def debug_islamabad():
    test_vector = embeddings.embed_query("house in Islamabad")
    result = vector_store._index.query(
        vector=test_vector,
        top_k=50,
        include_metadata=True,
        filter={"price_numeric": {"$lte": 15000000}}  # ← add price filter
    )
    return [
        {
            "location": m["metadata"].get("Location"),
            "price_numeric": m["metadata"].get("price_numeric"),
            "score": round(m["score"], 4)
        }
        for m in result["matches"]
        if "Islamabad" in m["metadata"].get("Location", "")
    ]

# # --- METADATA INSPECTION ---
# _test_vector = embeddings.embed_query("house in Lahore")
# _result = vector_store._index.query(vector=_test_vector, top_k=3, include_metadata=True)
# print("\n========== METADATA INSPECTION ==========")
# for i, match in enumerate(_result['matches']):
#     print(f"\n--- Doc {i+1} (score: {match['score']:.4f}) ---")
#     for key, value in match['metadata'].items():
#         print(f"  {key}: {repr(value)}  → type: {type(value).__name__}")
# print("=========================================\n")
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)