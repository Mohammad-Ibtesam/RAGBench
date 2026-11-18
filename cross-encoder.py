import requests

url = "http://localhost:8002/rerank"

payload = {
    "query": "What is Deep Learning?",
    "texts": [
        "Deep Learning is not...",
        "Deep learning is a subset of machine learning based on artificial neural networks.",
        "The weather is sunny today."
    ],
    "return_text": True,  # Optional: returns the original text alongside the score
    "truncate": True      # Optional: prevents errors if text exceeds model's max token limit
}

response = requests.post(url, json=payload)
response.raise_for_status()

results = response.json()

# Results are automatically sorted from highest to lowest relevance score
for item in results:
    print(f"Score: {item['score']:.4f} | Index: {item['index']} | Text: {item.get('text')}")