import pandas as pd
from dotenv import load_dotenv
from langchain_community.document_loaders import DataFrameLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
import re
import json

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "real-estate-listings"


# ─────────────────────────────────────────────
# PRICE PARSING
# ─────────────────────────────────────────────

def clean_price_to_int(price_str) -> int:
    """
    Converts price strings like 'PKR1.25 Crore', 'PKR75 Lakh', 'PKR1.2 Arab'
    into a plain integer (PKR).
    Arab = 1,000,000,000 | Crore = 10,000,000 | Lakh = 100,000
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
            "Area":     str(max_row.get("Area",     "N/A")),
            "Price":    str(max_row.get("Price",    "N/A")),
            "Beds":     str(max_row.get("Beds",     "N/A")),
            "Baths":    str(max_row.get("Baths",    "N/A")),
        },
        "min": {
            "price_numeric": int(min_row["price_numeric"]),
            "Location": str(min_row.get("Location", "N/A")),
            "Area":     str(min_row.get("Area",     "N/A")),
            "Price":    str(min_row.get("Price",    "N/A")),
            "Beds":     str(min_row.get("Beds",     "N/A")),
            "Baths":    str(min_row.get("Baths",    "N/A")),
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

    # 2. Parse prices
    df["price_numeric"] = df["Price"].apply(clean_price_to_int)
    save_price_extremes(df)

    # 3. Sanity check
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

    # 5. Keep only columns needed
    final_df = df[["combined_text", "price_numeric", "Area", "Location"]].reset_index(drop=True)

    # 6. Load into LangChain documents
    loader = DataFrameLoader(final_df, page_content_column="combined_text")
    documents = loader.load()
    print(f"\nLoaded {len(documents)} rows into documents")

    # 7. Split documents
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(documents)
    print(f"Split into {len(docs)} chunks for embedding")

    # 8. Assign stable unique IDs (prevents duplicate overwrites)
    for i, doc in enumerate(docs):
        doc.metadata["doc_id"] = str(i)
        # Chroma requires metadata values to be str/int/float/bool only.
        # Coerce price_numeric to float just in case pandas gave us numpy int64.
        doc.metadata["price_numeric"] = float(doc.metadata.get("price_numeric", 0))

    # 9. Embeddings
    print("\nLoading embeddings model...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 10. Wipe existing collection if it exists so re-runs are idempotent
    if os.path.exists(CHROMA_PATH):
        print(f"⚠️  Existing Chroma DB found at '{CHROMA_PATH}' — wiping for fresh ingest...")
        import shutil
        shutil.rmtree(CHROMA_PATH)

    # 11. Batch upsert into Chroma
    # Chroma handles persistence automatically via persist_directory.
    # No API key, no cloud — it just writes to disk.
    print(f"\nUploading {len(docs)} chunks to Chroma at '{CHROMA_PATH}'...")

    ids = [doc.metadata["doc_id"] for doc in docs]
    batch_size = 500   # Chroma handles larger batches than Pinecone safely
    total_batches = (len(docs) - 1) // batch_size + 1

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH,
    )

    for i in range(0, len(docs), batch_size):
        batch = docs[i:i + batch_size]
        batch_ids = ids[i:i + batch_size]
        vector_store.add_documents(batch, ids=batch_ids)
        print(f"  ✓ Batch {i // batch_size + 1}/{total_batches} uploaded")

    print(f"\n✅ Ingestion complete! {len(docs)} chunks stored in Chroma at '{CHROMA_PATH}'.")
    print("   You can now delete your PINECONE_API_KEY from .env — it's no longer needed.")


if __name__ == "__main__":
    main()