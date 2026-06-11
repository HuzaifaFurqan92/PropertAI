import os
import re
import json
import shelve
import hashlib
import numpy as np
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_community.query_constructors.chroma import ChromaTranslator

from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

load_dotenv()

# ─────────────────────────────────────────────
# EMBEDDINGS + VECTOR STORE
# ─────────────────────────────────────────────
print("Loading embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")

vector_store = Chroma(
    collection_name = "real-estate-listings",
    embedding = embeddings,
    persist_directory = CHROMA_PATH
)
# ─────────────────────────────────────────────
# LLM WITH FAILOVER
# ─────────────────────────────────────────────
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
            llm.invoke("hi")
            print(f"✓ Connected to: {model_name}")
            return llm
        except Exception as e:
            print(f"✗ {model_name} failed: {str(e)[:50]}")
            continue
    raise RuntimeError("All Groq models failed.")

print("Connecting to LLM...")
llm = get_llm()

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def extract_price_limit(query: str) -> int | None:
    query_lower = query.lower()
    crore = re.search(r'(?:under|below|less than|within)\s*([\d.]+)\s*crore', query_lower)
    lakh  = re.search(r'(?:under|below|less than|within)\s*([\d.]+)\s*lakh',  query_lower)
    if crore:
        return int(float(crore.group(1)) * 10_000_000)
    if lakh:
        return int(float(lakh.group(1)) * 100_000)
    return None

def extract_city(query: str) -> str | None:
    cities = ["islamabad", "lahore", "karachi", "rawalpindi", "peshawar", "quetta"]
    return next((c.capitalize() for c in cities if c in query.lower()), None)

def is_superlative_query(message: str) -> str | None:
    msg = message.lower()
    max_keywords = ["most expensive", "highest price", "priciest", "costliest", "most costly", "maximum price", "highest value", "top price"]
    min_keywords = ["cheapest", "least expensive", "lowest price", "most affordable", "minimum price", "budget", "lowest value", "most cheap"]
    for kw in max_keywords:
        if kw in msg: return "max"
    for kw in min_keywords:
        if kw in msg: return "min"
    return None

def get_extreme_property(direction: str) -> str:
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

def get_memory(user_id: str):
    return SQLChatMessageHistory(
        session_id=user_id,
        connection_string="sqlite:///chat_history.db"
    )

def format_docs(docs) -> str:
    return "\n.\n".join([doc.page_content for doc in docs])

# ─────────────────────────────────────────────
# SEMANTIC CACHE
# ─────────────────────────────────────────────
class LocalSemanticCache:
    def __init__(self, embedding_model, threshold=0.85, db_path="semantic_cache"):
        self.embedding_model = embedding_model
        self.threshold = threshold
        self.db_path = db_path

    def _load(self):
        with shelve.open(self.db_path) as db:
            return list(db.values())

    def _filter_fingerprint(self, query: str) -> str:
        q = query.lower()
        city_map = ["islamabad", "lahore", "karachi", "rawalpindi", "peshawar", "quetta"]
        city = next((c for c in city_map if c in q), "any")
        price_limit = extract_price_limit(query)
        price_bucket = (price_limit // 5_000_000) if price_limit else -1
        prop_types = ["house", "flat", "plot", "apartment", "villa"]
        prop = next((p for p in prop_types if p in q), "any")
        key = f"{city}|{price_bucket}|{prop}"
        return hashlib.md5(key.encode()).hexdigest()[:8]

    def lookup(self, current_query: str):
        storage = self._load()
        if not storage:
            return None
        current_vector = self.embedding_model.embed_query(current_query)
        current_fp = self._filter_fingerprint(current_query)
        best_score, matched_response = -1, None
        for item in storage:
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
        fp = self._filter_fingerprint(query)
        with shelve.open(self.db_path) as db:
            db[query] = {
                "query": query,
                "vector": vector,
                "response": full_response,
                "filter_fp": fp
            }
        print(f"💾 Cache Updated for: '{query}'")

semantic_cache = LocalSemanticCache(embedding_model=embeddings, threshold=0.85)

# ─────────────────────────────────────────────
# RETRIEVAL
# ─────────────────────────────────────────────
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

base_retriever = SelfQueryRetriever.from_llm(
    llm,
    vector_store,
    "Property listings",
    metadata_field_info,
    translator=ChromaTranslator(),
    search_kwargs={"k": 8},
    verbose=False,
    enable_limit=False,
)

fallback_similarity_retriever = vector_store.as_retriever(search_kwargs={"k": 5})

def deduplicate_docs(docs: list) -> list:
    seen = set()
    unique = []
    for doc in docs:
        key = (
            doc.metadata.get("Location", ""),
            doc.metadata.get("price_numeric", 0)
        )
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    return unique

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
        chroma_filter : dict | None = None
        conditions = []
        if price_limit:
            conditions.append({"price_numeric": {"$lte": float(price_limit)}})
            
        if city:
            conditions.append({"Location": {"$contains": city}})
            

        
        if len(conditions) == 1:
            chroma_filter = conditions[0]
        elif len(conditions) > 1:
            chroma_filter = {"$and": conditions}
 
        if chroma_filter:
            try:
                filtered_retriever = vector_store.as_retriever(
                    search_kwargs={"k": 20, "filter": chroma_filter}
                )
                docs = filtered_retriever.invoke(query)
                print(f"💰 Chroma filter returned {len(docs)} docs")
            except Exception as e:
                print(f"❌ Chroma filter failed: {e}. Falling back to similarity.")
                docs = fallback_similarity_retriever.invoke(query)
        else:
            docs = fallback_similarity_retriever.invoke(query)
            if city:
                filtered = [d for d in docs if city.lower() in d.metadata.get("Location", "").lower()]
                docs = filtered if filtered else docs
 
    return deduplicate_docs(docs)

# ─────────────────────────────────────────────
# FLASHRANK + RAG CHAIN
# ─────────────────────────────────────────────
compressor = FlashrankRerank(top_n=5)

retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=RunnableLambda(smart_fallback_retrieval)
)

QA_CHAIN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a professional real estate agent. Use the context and chat history to answer. If you don't know the answer, say you don't have that listing.\nContext:\n{context}"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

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

print("✅ Core pipeline ready.")