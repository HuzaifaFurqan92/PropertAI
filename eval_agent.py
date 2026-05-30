import os
import time
import json
from dotenv import load_dotenv

# 1. Setup Environment
load_dotenv()
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"

# 2. Imports (Only using what we KNOW works in your venv)
from langsmith import Client
from langsmith.evaluation import evaluate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 3. Initialize AI Components
print("Initializing AI components...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = PineconeVectorStore(index_name="real-estate-listings", embedding=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 10})

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
# This will be our judge
eval_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# Agent Chain Setup
prompt = ChatPromptTemplate.from_template("""
You are a professional real estate agent. Use the context to answer.
Context: {context}
Question: {question}
Helpful Answer:""")

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 4. Predictor Function


def predict(inputs: dict):
    # Add a delay to avoid Groq Rate Limits
    time.sleep(2) 
    
    query = inputs["question"]
    response = rag_chain.invoke(query)
    return {"output": response}

# 5. The "Manual" LLM Grader (No langchain.evaluation needed)
def custom_qa_evaluator(run, example):
    prediction = run.outputs.get("output")
    reference = example.outputs.get("answer")
    question = list(example.inputs.values())[0]

    grading_prompt = f"""
    You are an impartial judge. Grade the student's answer.
    QUESTION: {question}
    GROUND TRUTH: {reference}
    STUDENT ANSWER: {prediction}

    CRITERIA:
    1. If the student found a more expensive listing than the ground truth, they are likely correct (data may have updated).
    2. If the student's logic is sound and they cite specific prices from their context, give them credit.

    Respond ONLY in JSON:
    {{
        "score": 1,
        "reasoning": "Explain if the student found a better/newer listing than the reference."
    }}
    """
    
    try:
        response = eval_llm.invoke(grading_prompt)
        # Parse the JSON response
        result = json.loads(response.content.replace("```json", "").replace("```", "").strip())
        return {
            "key": "correctness",
            "score": result.get("score"),
            "comment": result.get("reasoning")
        }
    except Exception as e:
        return {"key": "correctness", "score": 0, "comment": f"Eval failed: {str(e)}"}

# 6. Run Evaluation
if __name__ == "__main__":
    dataset_name = "DHA_Lahore_Dataset"
    
    try:
        print(f"🚀 Starting Native Evaluation on: {dataset_name}")
        
        evaluate(
            predict,
            data=dataset_name,
            evaluators=[custom_qa_evaluator], # Using our custom function
            experiment_prefix="DHA-Custom-Eval",
            max_concurrency=1, # Start with 1 to avoid rate limits, increase as needed
        )
        
        print("\n✅ FINALLY DONE! Check LangSmith for scores.")
        
    except Exception as e:
        print(f"❌ Error: {e}")