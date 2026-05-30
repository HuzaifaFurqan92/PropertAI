import os
import time
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA

load_dotenv()

# Confirmed available on your key — ordered by speed/cost efficiency
GROQ_MODELS = [
    "llama-3.3-70b-versatile", # Highly intelligent, great for RAG
    "llama-3.1-8b-instant",     # Faster, lower quota usage
    "mixtral-8x7b-32768"       # Great fallback
]

def get_llm():
    """Try each model in Groq to handle rate limits."""
    for model_name in GROQ_MODELS:
        try:
            llm = ChatGroq(
                model=model_name,
                temperature=0.7, # Lowered slightly for better factual RAG
                groq_api_key=os.getenv("GROQ_API_KEY"),
                max_retries=2
            )
            # Connectivity check
            llm.invoke("Are you online?")
            print(f"✓ Backend connected to Groq: {model_name}")
            return llm
        except Exception as e:
            print(f"✗ {model_name} unavailable: {str(e)[:50]}")
            continue
    raise RuntimeError("All Groq models failed to initialize.")


def main():
    if not os.getenv("GOOGLE_API_KEY"):
        print("Error: GOOGLE_API_KEY not found.")
        return

    print("Loading embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vector_store = PineconeVectorStore(
        index_name="real-estate-listings",
        embedding=embeddings
    )

    print("Connecting to Groq...")
    try:
        llm = get_llm()
    except RuntimeError as e:
        print(f"\nError: {e}")
        return

    template = """
    You are a professional real estate agent. Use the following pieces of retrieved
    context to answer the user's question.
    If you don't know the answer based on the context, just say you don't have that
    specific listing — don't make anything up.
    Keep the response friendly and professional.

    Context: {context}
    Question: {question}

    Helpful Answer:"""

    QA_CHAIN_PROMPT = PromptTemplate(
        input_variables=["context", "question"],
        template=template
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT},
        input_key="question"
    )

    query = input("\nReal Estate Bot: How can I help you today?\n> ")

    if query:
        print("\nThinking...")
        try:
            response = qa_chain.invoke(query)
            print(f"\nAI Agent: {response['result']}")
        except Exception as e:
            err_str = str(e)
            if "429" in err_str:
                print("\nRate limit hit mid-conversation. Wait ~60s and retry.")
            else:
                print(f"\nError: {e}")

if __name__ == "__main__":
    main()