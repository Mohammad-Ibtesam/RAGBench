import math
import re
from openai import OpenAI

# Point to the local server's OpenAI-compatible API endpoint (strip the #/chat/... browser hash)
BASE_URL = "http://127.0.0.1:8000/v1"
API_KEY = "EMPTY"  # Replace with your local API key if Open WebUI/auth is enabled
MODEL_ID = "SciPhi-Self-RAG-Mistral-7B-32k"  # Match the exact model name in your UI

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# Sample knowledge base documents (replace with your real retriever/DB lookup)
KNOWLEDGE_BASE = [
    "Project Apollo-X uses a dual-stage liquid oxygen propulsion system rated at 450 kN.",
    "Apollo-X telemetry packets are transmitted over Ka-band at 120 Mbps.",
    "Maintenance windows for the cluster occur every Sunday at 02:00 UTC.",
]


def format_prompt(query: str, passage: str | None = None) -> str:
    prompt = f"### Instruction:\n{query}\n\n### Response:\n"
    if passage:
        prompt += f"[Retrieval]<paragraph>{passage}</paragraph>"
    return prompt


def strip_reflection_tokens(text: str) -> str:
    return re.sub(
        r"\[(Retrieval|No Retrieval|Relevant|Irrelevant|Fully supported|Partially supported|No support / Contradictory|Utility:\d)\]",
        "",
        text,
    ).strip()


def ask_self_rag(query: str) -> str:
    # 1. Check whether the model needs external retrieval
    check = client.completions.create(
        model=MODEL_ID,
        prompt=format_prompt(query),
        max_tokens=1,
        temperature=0.0,
        extra_body={"skip_special_tokens": False},
    )
    needs_retrieval = "[Retrieval]" in check.choices[0].text

    # 2. If no retrieval is needed, answer directly from model weights
    if not needs_retrieval:
        direct = client.completions.create(
            model=MODEL_ID,
            prompt=format_prompt(query) + "[No Retrieval]",
            max_tokens=300,
            temperature=0.2,
            extra_body={"skip_special_tokens": True},
        )
        return strip_reflection_tokens(direct.choices[0].text)

    # 3. Evaluate all retrieved passages in parallel and pick the best verified answer
    prompts = [format_prompt(query, doc) for doc in KNOWLEDGE_BASE]
    batch = client.completions.create(
        model=MODEL_ID,
        prompt=prompts,
        max_tokens=300,
        temperature=0.0,
        logprobs=5,
        extra_body={"skip_special_tokens": False},
    )

    best_answer = None
    best_score = -1.0

    for choice in batch.choices:
        raw = choice.text
        if "[Relevant]" not in raw or "[Irrelevant]" in raw:
            continue

        support = 1.0 if "[Fully supported]" in raw else (0.5 if "[Partially supported]" in raw else 0.0)
        util_match = re.search(r"\[Utility:(\d)\]", raw)
        utility = (int(util_match.group(1)) / 5.0) if util_match else 0.5

        token_lps = [max(lp.values()) for lp in (choice.logprobs.top_logprobs or []) if lp]
        confidence = math.exp(sum(token_lps) / max(len(token_lps), 1)) if token_lps else 0.5

        score = support + (0.5 * utility) + confidence
        if score > best_score:
            best_score = score
            best_answer = strip_reflection_tokens(raw)

    return best_answer or "No verified answer found in the provided documents."


if __name__ == "__main__":
    question = "What are the last 5?"
    print("Question:", question)
    print("Answer:", ask_self_rag(question))