import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas import EvaluationDataset, evaluate
from ragas.embeddings.base import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics import AnswerRelevancy, FactualCorrectness, Faithfulness

load_dotenv()

DUMMY_SAMPLES = [
    {
        "user_input": "What is the refund window?",
        "retrieved_contexts": [
            "Customers can request a full refund within 30 days of purchase."
        ],
        "response": "You have 30 days from purchase to get a full refund.",
        "reference": "Refunds are allowed within 30 days of purchase.",
    }
]

evaluator_llm = llm_factory(
    "openai/gpt-oss-120b",
    provider="openai",
    client=AsyncOpenAI(
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
    ),
)

evaluator_embeddings = embedding_factory(
    provider="openai",
    model="nomic-embed-text",
    client=AsyncOpenAI(
        base_url="http://localhost:8080/v1",
        api_key="not-needed",
    ),
)

DATASET_PATHS = {
    "Standard RAG": Path("ragas_data/standard_ragas.json"),
    "Agentic RAG": Path("ragas_data/agentic_ragas.json"),
}


def run_eval(label: str, samples: list[dict]) -> None:
    dataset = EvaluationDataset.from_list(samples)
    results = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), FactualCorrectness(), AnswerRelevancy()],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )
    print(f"\n=== {label} ({len(samples)} samples) ===")
    print(results)


if all(path.exists() for path in DATASET_PATHS.values()):
    for label, path in DATASET_PATHS.items():
        loaded_samples = json.loads(path.read_text(encoding="utf-8"))
        run_eval(label, loaded_samples)
else:
    run_eval("Dummy Sample", DUMMY_SAMPLES)