"""RAG quality evaluation: Faithfulness, Context Precision, and Context Recall.

Supports three scoring engines:
  * `ragas`     Official Ragas metrics (`Faithfulness`,
                `LLMContextPrecisionWithReference`, `LLMContextRecall`) using
                Archivist's configured Groq/OpenAI chat model + FastEmbed
                embeddings (install optional `requirements-eval.txt`).
  * `llm`       Built-in structured Pydantic LLM-as-a-Judge using the
                configured chat model (zero extra dependencies).
  * `heuristic` Fast offline deterministic scoring for CI and smoke checks
                (Average Precision@k for context precision, reference fact
                coverage for context recall, and context-grounded token
                support for faithfulness).
"""
from __future__ import annotations

import importlib.util
import re
import statistics
import time
from collections import defaultdict
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
    "were", "will", "with", "per", "under", "into", "their", "this", "they",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class RagJudgeScores(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=1)


def _normalise(text: str) -> str:
    return " ".join((text or "").split()).lower()


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS}


def compute_context_precision(retrieved_files: list[str], expected_documents: list[str]) -> float:
    """Average Precision@k: rewards placing relevant documents higher in the ranking."""
    if not retrieved_files or not expected_documents:
        return 0.0
    expected = set(expected_documents)
    hits = 0
    precision_sum = 0.0
    for rank, file_name in enumerate(retrieved_files, start=1):
        if file_name in expected:
            hits += 1
            precision_sum += hits / rank
    if hits == 0:
        return 0.0
    return round(precision_sum / hits, 4)


def compute_context_recall(retrieved_chunks: list[str], answer_contains: list[str]) -> float:
    """Fraction of required ground-truth facts present in the retrieved context."""
    if not answer_contains:
        return 1.0
    joined = _normalise(" ".join(retrieved_chunks))
    matched = sum(1 for fact in answer_contains if _normalise(fact) in joined)
    return round(matched / len(answer_contains), 4)


def compute_heuristic_faithfulness(answer: str, retrieved_chunks: list[str]) -> float:
    """Offline faithfulness proxy: fraction of answer content tokens supported by context."""
    answer_tokens = _content_tokens(answer)
    if not answer_tokens:
        return 0.0
    context_tokens = _content_tokens(" ".join(retrieved_chunks))
    if not context_tokens:
        return 0.0
    supported = len(answer_tokens & context_tokens)
    return round(supported / len(answer_tokens), 4)


def ragas_available() -> bool:
    return importlib.util.find_spec("ragas") is not None


async def score_with_llm_judge(
    *,
    model: Any,
    query: str,
    answer: str,
    contexts: list[str],
    reference_answer: str,
) -> RagJudgeScores:
    """Score one RAG sample on [0, 1] using a strict Pydantic LLM judge."""
    system_prompt = (
        "You are a strict RAG evaluation judge. Score the assistant's response from 0.0 to 1.0 on:\n"
        "- faithfulness: Are all claims in the answer directly supported by the retrieved context? "
        "(1.0 = completely grounded, 0.0 = hallucinated or contradicts context)\n"
        "- context_precision: Are the retrieved chunks relevant to the question and ranked cleanly? "
        "(1.0 = relevant chunks at the top, 0.0 = irrelevant noise)\n"
        "- context_recall: Does the retrieved context contain all facts needed for the reference answer? "
        "(1.0 = complete coverage, 0.0 = missing key facts)\n"
        "Provide concise reasoning."
    )
    context_block = "\n\n---\n\n".join(contexts) if contexts else "(no context retrieved)"
    user_prompt = (
        f"Question:\n{query}\n\n"
        f"Reference answer:\n{reference_answer}\n\n"
        f"Retrieved context:\n{context_block}\n\n"
        f"Assistant answer:\n{answer}"
    )
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

    if callable(getattr(model, "with_structured_output", None)):
        for method in ("json_schema", "function_calling"):
            try:
                structured = model.with_structured_output(RagJudgeScores, method=method)
                result = await structured.ainvoke(messages)
                if isinstance(result, RagJudgeScores):
                    return result
                return RagJudgeScores.model_validate(result)
            except Exception:
                continue

    # Fallback for simple models or test stubs without with_structured_output.
    import json

    raw = await model.ainvoke(
        [
            SystemMessage(
                content=(
                    f"{system_prompt}\nReturn ONLY valid JSON matching:\n"
                    f"{json.dumps(RagJudgeScores.model_json_schema())}"
                )
            ),
            HumanMessage(content=user_prompt),
        ]
    )
    content = getattr(raw, "content", str(raw)).strip()
    start, end = content.find("{"), content.rfind("}")
    return RagJudgeScores.model_validate(json.loads(content[start : end + 1]))


def score_batch_with_ragas(
    *,
    samples: list[dict[str, Any]],
    llm: Any,
    embeddings: Any,
) -> list[dict[str, float]]:
    """Run official Ragas Faithfulness, Context Precision, and Context Recall."""
    if not ragas_available():
        raise ImportError(
            "Ragas is not installed. Run `pip install -r requirements-eval.txt` or pass `--judge llm`."
        )

    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
    )

    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=s["query"],
                response=s["answer"],
                retrieved_contexts=s["contexts"],
                reference=s["reference_answer"],
            )
            for s in samples
        ]
    )
    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
    )
    df = result.to_pandas()
    scored: list[dict[str, float]] = []
    for _, row in df.iterrows():
        scored.append(
            {
                "faithfulness": round(float(row.get("faithfulness", 0.0) or 0.0), 4),
                "context_precision": round(
                    float(row.get("llm_context_precision_with_reference", 0.0) or 0.0), 4
                ),
                "context_recall": round(float(row.get("context_recall", 0.0) or 0.0), 4),
            }
        )
    return scored


async def _generate_grounded_answer(model: Any, query: str, contexts: list[str]) -> str:
    """Generate an answer using the exact untrusted-data framing used in production."""
    from app.services import guardrails

    context_block = guardrails.wrap_untrusted("\n\n".join(contexts))
    response = await model.ainvoke(
        [
            SystemMessage(
                content=(
                    "You are an internal knowledge assistant. Answer concisely and strictly "
                    "from the retrieved internal context. If the context does not contain "
                    "the answer, state that clearly."
                )
            ),
            HumanMessage(
                content=f"User query:\n{query}\n\nRetrieved context:\n{context_block}"
            ),
        ]
    )
    return str(getattr(response, "content", response)).strip()


async def evaluate_rag_quality(
    cases: list[dict[str, Any]],
    *,
    store: Any,
    model: Any | None = None,
    k: int = 4,
    mode: str = "hybrid_rerank",
    judge: str = "auto",
    baseline_only: bool = False,
) -> dict[str, Any]:
    """Run end-to-end RAG evaluation returning Faithfulness, Context Precision & Recall."""
    mode_flags = {
        "dense": (False, False),
        "hybrid": (True, False),
        "hybrid_rerank": (True, True),
    }
    use_hybrid, use_reranker = mode_flags[mode]

    resolved_judge = "heuristic" if baseline_only else judge
    if resolved_judge == "auto":
        if ragas_available() and model is not None:
            resolved_judge = "ragas"
        elif model is not None:
            resolved_judge = "llm"
        else:
            resolved_judge = "heuristic"

    samples: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    for case in cases:
        started = time.perf_counter()
        results = store.search_chunks(
            case["query"],
            k=k,
            owner_id=1,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
        )
        contexts = [r["content"] for r in results]
        files = [r["file_name"] for r in results]

        if baseline_only or model is None:
            # Offline deterministic mode uses the top retrieved context as the grounded response.
            answer = contexts[0] if contexts else ""
        else:
            answer = await _generate_grounded_answer(model, case["query"], contexts)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)

        samples.append(
            {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "expected_documents": case["expected_documents"],
                "answer_contains": case["answer_contains"],
                "reference_answer": case["reference_answer"],
                "retrieved_files": files,
                "contexts": contexts,
                "answer": answer,
            }
        )

    rows: list[dict[str, Any]] = []
    if resolved_judge == "ragas":
        ragas_scores = score_batch_with_ragas(
            samples=samples,
            llm=model,
            embeddings=store.embeddings,
        )
        for sample, score in zip(samples, ragas_scores, strict=False):
            rows.append({**sample, **score, "reasoning": "Scored by Ragas"})
    elif resolved_judge == "llm" and model is not None:
        for sample in samples:
            judged = await score_with_llm_judge(
                model=model,
                query=sample["query"],
                answer=sample["answer"],
                contexts=sample["contexts"],
                reference_answer=sample["reference_answer"],
            )
            rows.append(
                {
                    **sample,
                    "faithfulness": round(judged.faithfulness, 4),
                    "context_precision": round(judged.context_precision, 4),
                    "context_recall": round(judged.context_recall, 4),
                    "reasoning": judged.reasoning,
                }
            )
    else:
        for sample in samples:
            rows.append(
                {
                    **sample,
                    "faithfulness": compute_heuristic_faithfulness(
                        sample["answer"], sample["contexts"]
                    ),
                    "context_precision": compute_context_precision(
                        sample["retrieved_files"], sample["expected_documents"]
                    ),
                    "context_recall": compute_context_recall(
                        sample["contexts"], sample["answer_contains"]
                    ),
                    "reasoning": "Offline deterministic scoring",
                }
            )

    def summarise(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        return {
            "n": n,
            "faithfulness": round(sum(r["faithfulness"] for r in subset) / n, 3),
            "context_precision": round(sum(r["context_precision"] for r in subset) / n, 3),
            "context_recall": round(sum(r["context_recall"] for r in subset) / n, 3),
        }

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)

    return {
        "suite": "rag_quality",
        "key": "rag_quality",
        "mode": mode,
        "judge": resolved_judge,
        "cases": len(rows),
        "k": k,
        "latency_p50_ms": round(statistics.median(latencies_ms), 1) if latencies_ms else None,
        **summarise(rows),
        "per_category": {c: summarise(rs) for c, rs in sorted(by_category.items())},
        "rows": rows,
    }
