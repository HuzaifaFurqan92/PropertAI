import pandas as pd
from dotenv import load_dotenv
from langchain_community.document_loaders import DataFrameLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
import os
import time
import re
import json

load_dotenv()


# ─────────────────────────────────────────────
# SUPERLATIVE HELPERS (used at query time)
# ─────────────────────────────────────────────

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
    """Directly queries Pinecone metadata to find the most/least expensive property."""
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index("real-estate-listings")

    results = index.query(
        vector=[0.0] * 384,
        top_k=100,
        include_metadata=True,
        include_values=False
    )

    matches = results.get("matches", [])
    if not matches:
        return "I couldn't find any listings at the moment."

    valid = [
        m for m in matches
        if m.get("metadata", {}).get("price_numeric", 0) > 0
    ]

    if not valid:
        return "I couldn't find any listings with valid prices."

    sorted_matches = sorted(
        valid,
        key=lambda x: x["metadata"].get("price_numeric", 0),
        reverse=(direction == "max")
    )

    top = sorted_matches[0]["metadata"]
    label = "most expensive" if direction == "max" else "cheapest"
    price = top.get("price_numeric", 0)

    if price >= 10_000_000:
        price_str = f"PKR {price / 10_000_000:.1f} Crore"
    elif price >= 100_000:
        price_str = f"PKR {price / 100_000:.1f} Lakh"
    else:
        price_str = f"PKR {price:,}"

    return (
        f"The {label} property I have is located at "
        f"{top.get('Location', 'N/A')}, "
        f"priced at {price_str}. "
        f"Area: {top.get('Area', 'N/A')}."
    )


# ─────────────────────────────────────────────
# PRICE PARSING
# ─────────────────────────────────────────────

def clean_price_to_int(price_str) -> int:
    """
    Converts price strings like 'PKR1.25 Crore', 'PKR75 Lakh', 'PKR1.2 Arab'
    into a plain integer (PKR).
    Arab = 1,000,000,000 (1 billion)
    Crore = 10,000,000
    Lakh = 100,000
    """
    if pd.isna(price_str):
        return 0
    text = str(price_str).lower().replace(",", "").strip()
    numbers = re.findall(r"(\d+\.?\d*)", text)
    if not numbers:
        return 0
    val = float(numbers[0])

    if "arab" in text:
        val *= 1_000_000_000
    elif "crore" in text:
        val *= 10_000_000
    elif "lakh" in text:
        val *= 100_000
    else:
        # Fallback: if the number is suspiciously small, assume Crore
        if val < 1000:
            val *= 10_000_000

    return int(val)


# ─────────────────────────────────────────────
# SAVE PRICE EXTREMES
# ─────────────────────────────────────────────

def save_price_extremes(df: pd.DataFrame):
    """Save max and min price rows to price_extremes.json at ingest time."""
    valid_df = df[df["price_numeric"] > 0]

    max_row = valid_df.loc[valid_df["price_numeric"].idxmax()]
    min_row = valid_df.loc[valid_df["price_numeric"].idxmin()]

    extremes = {
        "max": {
            "price_numeric": int(max_row["price_numeric"]),
            "Location": str(max_row.get("Location", "N/A")),
            "Area": str(max_row.get("Area", "N/A")),
            "Price": str(max_row.get("Price", "N/A")),
            "Beds": str(max_row.get("Beds", "N/A")),
            "Baths": str(max_row.get("Baths", "N/A")),
        },
        "min": {
            "price_numeric": int(min_row["price_numeric"]),
            "Location": str(min_row.get("Location", "N/A")),
            "Area": str(min_row.get("Area", "N/A")),
            "Price": str(min_row.get("Price", "N/A")),
            "Beds": str(min_row.get("Beds", "N/A")),
            "Baths": str(min_row.get("Baths", "N/A")),
        },
    }

    with open("price_extremes.json", "w") as f:
        json.dump(extremes, f, indent=2)

    print(f"✓ Saved extremes → Max: {max_row['Price']} | Min: {min_row['Price']}")


# ─────────────────────────────────────────────
# MAIN INGESTION
# ─────────────────────────────────────────────

def main():
    # 1. Load CSV
    df = pd.read_csv("raw_listings.csv")
    df.dropna(subset=["Price", "Location"], inplace=True)
    # NOTE: do NOT drop_duplicates — cheap listings can have identical
    # text to pricier ones and would get overwritten in Pinecone.

    # 2. Parse prices
    df["price_numeric"] = df["Price"].apply(clean_price_to_int)
    save_price_extremes(df)

    # 3. Sanity check — print top 10 by price
    print("\nTop 10 most expensive listings:")
    print(df[["Price", "price_numeric", "Location"]]
          .sort_values(by="price_numeric", ascending=False)
          .head(10)
          .to_string())

    # 4. Build combined text for embedding
    df["combined_text"] = df.apply(lambda x: (
        f"Property Location: {x['Location']}. "
        f"Price: {x['Price']}. "
        f"Area: {x['Area']}. "
        f"Beds: {x['Beds']}, Baths: {x['Baths']}."
    ), axis=1)

    # 5. Keep only columns needed for vectorstore
    final_df = df[["combined_text", "price_numeric", "Area", "Location"]].reset_index(drop=True)

    # 6. Load into LangChain documents
    loader = DataFrameLoader(final_df, page_content_column="combined_text")
    documents = loader.load()
    print(f"\nLoaded {len(documents)} rows into documents")

    # 7. Split documents
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(documents)
    print(f"Split into {len(docs)} chunks for embedding")

    # 8. Embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 9. Pinecone setup
    api_key = os.getenv("PINECONE_API_KEY")
    pc = Pinecone(api_key=api_key)
    index_name = "real-estate-listings"

    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if index_name in existing_indexes:
        desc = pc.describe_index(index_name)
        if desc.dimension != 384:
            print(f"Deleting existing index (wrong dimension: {desc.dimension})...")
            pc.delete_index(index_name)
            time.sleep(5)
            existing_indexes.remove(index_name)

    if index_name not in existing_indexes:
        print(f"Creating new index: {index_name}...")
        pc.create_index(
            name=index_name,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)
        print("✓ Index ready")

    # 10. Assign stable unique IDs to every chunk
    #     This prevents cheaper listings from being silently overwritten
    #     by duplicate content hashes during upsert.
    for i, doc in enumerate(docs):
        doc.metadata["doc_id"] = str(i)

    # 11. Batch upsert in chunks of 100
    print(f"\nUploading {len(docs)} chunks to Pinecone...")
    vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    batch_size = 100
    total_batches = (len(docs) - 1) // batch_size + 1

    for i in range(0, len(docs), batch_size):
        batch = docs[i:i + batch_size]
        ids = [doc.metadata["doc_id"] for doc in batch]
        vector_store.add_documents(batch, ids=ids)
        print(f"  ✓ Batch {i // batch_size + 1}/{total_batches} uploaded")

    print("\n✅ Ingestion complete! All listings are now in Pinecone.")


if __name__ == "__main__":
    main()