import asyncio
import httpx
import sys

async def send_query(step_title: str, feature_desc: str, message: str):
    url = "http://127.0.0.1:8000/stream_chat"
    payload = {
        "message": message,
        "user_id": "portfolio_demo_user"
    }
    
    print("\n" + "=" * 70)
    print(f" {step_title}")
    print(f" ARCHITECTURE FEATURE: {feature_desc}")
    print(f" USER QUERY: '{message}'")
    print("=" * 70)
    print("Streaming Response: ", end="", flush=True)
    
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream("POST", url, json=payload) as response:
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        token = line[6:]
                        if token == "[DONE]":
                            print("\n\n🏁 [Stream Finished]")
                            break
                        else:
                            print(token, end="" if "\n" in token else "", flush=True)
    except Exception as e:
        print(f"\n Client Connection Error: {e}")

if __name__ == "__main__":
    # Check if the user forgot to pass a run number
    if len(sys.argv) < 2 or sys.argv[1] not in ["1", "2", "3"]:
        print("\n Missing Run Identifier!")
        print("Usage:")
        print("  py test.py 1  -> Run Step 1 (Cold DB Run)")
        print("  py test.py 2  -> Run Step 2 (Semantic Cache Hit)")
        print("  py test.py 3  -> Run Step 3 (Superlative Bypass)")
        sys.exit(1)

    run_choice = sys.argv[1]

    if run_choice == "1":
        asyncio.run(send_query(
            "RUN 1: DATABASE COLD RUN", 
            "Metadata Fallback Routing + FlashRank Cross-Encoder Reranking",
            "Show me a nice house in Islamabad under 1 crore."
        ))
    elif run_choice == "2":
        asyncio.run(send_query(
            "RUN 2: SEMANTIC CACHE LOOKUP", 
            "NumPy Cosine Similarity Matrix (Different Words, Same Context)",
            "Can you find a good home in Islamabad for less than 3 crore?"
        ))
    elif run_choice == "3":
        asyncio.run(send_query(
            "RUN 3: SUPERLATIVE ALGORITHM BYPASS", 
            "Pre-computed Price Extremes JSON Router (Max/Min Keyword Detection)",
            "What is the most expensive property you have?"
        ))