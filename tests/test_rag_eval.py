"""Offline unit tests for the Phase 4 RAG quality evaluation suite."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.rag_eval import (
    RagJudgeScores,
    compute_context_precision,
    compute_context_recall,
    compute_heuristic_faithfulness,
    evaluate_rag_quality,
    score_batch_with_ragas,
    score_with_llm_judge,
)
from evals.run_eval import HARD_CORPUS, RAG_QUALITY_SET, THRESHOLDS, check_thresholds, load


class TestRagQualityDatasetIntegrity:
    def test_dataset_rows_and_corpus_files_are_valid(self):
        rows = load(RAG_QUALITY_SET)
        assert len(rows) >= 12
        seen_ids: set[str] = set()
        for row in rows:
            assert row["id"] not in seen_ids
            seen_ids.add(row["id"])
            assert row["category"] in {"near_duplicate", "paraphrase", "single_doc", "multi_doc"}
            assert row["query"].strip()
            assert row["reference_answer"].strip()
            assert row["expected_documents"]
            assert row["answer_contains"]
            for file_name in row["expected_documents"]:
                corpus_file = HARD_CORPUS / file_name
                assert corpus_file.exists(), f"Missing corpus file {file_name}"


class TestDeterministicRagMetrics:
    def test_context_precision_rewards_top_ranked_relevant_docs(self):
        assert compute_context_precision(["a.txt", "b.txt"], ["a.txt"]) == 1.0
        # Relevant doc at rank 2 -> precision@2 = 0.5
        assert compute_context_precision(["noise.txt", "a.txt"], ["a.txt"]) == 0.5
        assert compute_context_precision(["noise.txt", "other.txt"], ["a.txt"]) == 0.0

    def test_context_recall_measures_fact_coverage(self):
        chunks = ["US employees accrue 18 days of paid time off each year."]
        assert compute_context_recall(chunks, ["18 days of paid time off"]) == 1.0
        assert (
            compute_context_recall(chunks, ["18 days of paid time off", "24 days of paid leave"])
            == 0.5
        )
        assert compute_context_recall(chunks, ["missing fact"]) == 0.0

    def test_heuristic_faithfulness_penalises_unsupported_claims(self):
        contexts = ["US employees accrue 18 days of paid time off per year."]
        grounded = compute_heuristic_faithfulness(
            "US employees accrue 18 days of paid time off.", contexts
        )
        hallucinated = compute_heuristic_faithfulness(
            "Engineers receive unlimited cryptocurrency bonuses in Mars orbit.", contexts
        )
        assert grounded > 0.85
        assert hallucinated < 0.25


class TestRagJudgesAndEndToEnd:
    @pytest.mark.asyncio
    async def test_llm_judge_uses_structured_pydantic_output(self):
        class FakeStructured:
            async def ainvoke(self, messages):
                return RagJudgeScores(
                    faithfulness=0.95,
                    context_precision=0.9,
                    context_recall=1.0,
                    reasoning="Fully grounded in retrieved context.",
                )

        class FakeModel:
            def with_structured_output(self, schema, *, method="json_schema"):
                assert schema is RagJudgeScores
                return FakeStructured()

        scores = await score_with_llm_judge(
            model=FakeModel(),
            query="What is the hotel cap?",
            answer="The hotel cap is 220 USD per night.",
            contexts=["Tier-one city hotel cap is 220 USD per night."],
            reference_answer="220 USD per night.",
        )
        assert scores.faithfulness == 0.95
        assert scores.context_precision == 0.9
        assert scores.context_recall == 1.0

    def test_ragas_raises_clear_install_hint_when_unavailable(self, monkeypatch):
        monkeypatch.setattr("evals.rag_eval.ragas_available", lambda: False)
        with pytest.raises(ImportError, match="requirements-eval.txt"):
            score_batch_with_ragas(samples=[], llm=None, embeddings=None)

    @pytest.mark.asyncio
    async def test_evaluate_rag_quality_end_to_end_and_threshold_gate(self):
        class FakeStore:
            def search_chunks(self, query, k=4, owner_id=None, **kwargs):
                return [
                    {
                        "document_id": 1,
                        "file_name": "travel_policy.txt",
                        "content": "The hotel cap in tier-one cities is 220 USD per night.",
                        "score": 0.99,
                    }
                ]

        cases = [
            {
                "id": "rag-sd-02",
                "category": "single_doc",
                "query": "What is the hotel cap in tier-one cities?",
                "expected_documents": ["travel_policy.txt"],
                "answer_contains": ["220 USD per night"],
                "reference_answer": "The hotel cap in tier-one cities is 220 USD per night.",
            }
        ]
        report = await evaluate_rag_quality(
            cases,
            store=FakeStore(),
            model=None,
            k=4,
            mode="hybrid_rerank",
            judge="heuristic",
            baseline_only=True,
        )
        assert report["suite"] == "rag_quality"
        assert report["faithfulness"] == 1.0
        assert report["context_precision"] == 1.0
        assert report["context_recall"] == 1.0

        thresholds = json.loads(Path(THRESHOLDS).read_text())
        assert check_thresholds([report], thresholds) == []
