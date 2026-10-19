"""ArogyaSaathi Retrieval Evaluation Harness.

Provides rigorous, reproducible evaluation of retrieval models (BM25, Hybrid)
against verified healthcare document corpora and ground-truth evaluation datasets.

METRICS & FORMULAS:
1. HitRate@k (Binary/Success Recall@k):
   Fraction of answerable queries for which at least one expected relevant page
   appears in the top-k retrieved results.
   HitRate@k = (1 / |Q_ans|) * sum(1 if any(p in expected_pages for p in top_k_pages) else 0)

2. Mean Reciprocal Rank (MRR@k):
   Evaluates rank quality of the first relevant retrieved page within top-k.
   MRR@k = (1 / |Q_ans|) * sum(1 / rank_first_hit if rank_first_hit <= k else 0)

3. Mean Page Coverage Recall@k:
   Measures the fraction of distinct expected pages retrieved within top-k.
   PageRecall@k = (1 / |Q_ans|) * sum(|expected_pages ∩ top_k_pages| / |expected_pages|)

SAFETY AND GOVERNANCE PRINCIPLES:
1. Production Trust Enforcement:
   `allow_unverified_dev_chunks=True` is strictly prohibited during evaluation to prevent
   testing against fabricated, unverified, or synthetic test chunks.
2. Offline Evaluation Mode:
   Evaluations are explicitly labelled with `offline_evaluation_mode=True`. This permits
   evaluation of verified candidate chunks before production index-store promotion without
   altering the document's production indexing status (`is_indexed=False`).
3. Non-Answerable Queries:
   Out-of-scope/unanswerable queries are tracked separately. Lexical or dense retrieval
   hits for unanswerable queries reflect surface token similarity, NOT proof of an answer.
"""

import argparse
import json
import logging
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.ingestion.manifest_loader import ManifestLoader
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.schemas.documents import DocumentChunk
from app.schemas.evaluation import (
    EvalDataset,
    EvalQuestion,
    QuestionEvaluationResult,
    RetrievalEvaluationReport,
    RetrievedChunkCitation,
)

logger = logging.getLogger(__name__)


class RetrievalEvaluator:
    """Evaluates BM25 and Hybrid retrieval components against an evaluation dataset."""

    def __init__(
        self,
        retriever: BM25Retriever | HybridRetriever,
        top_k: int = 5,
    ) -> None:
        """Initialize the evaluator with a pre-configured retriever.

        Args:
            retriever: Configured BM25Retriever or HybridRetriever instance.
            top_k: Rank cutoff for evaluation metrics (positive integer, default 5).

        Raises:
            TypeError: If retriever or top_k have invalid types.
            ValueError: If top_k <= 0, allow_unverified_dev_chunks=True, or retriever is empty.
        """
        if not isinstance(retriever, (BM25Retriever, HybridRetriever)):
            raise TypeError(
                f"retriever must be BM25Retriever or HybridRetriever, got {type(retriever).__name__}."
            )

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")

        # Enforce governance rule: allow_unverified_dev_chunks must NEVER be used for evaluation
        if retriever.allow_unverified_dev_chunks:
            raise ValueError(
                "Evaluation with allow_unverified_dev_chunks=True is prohibited. "
                "Initialize the retriever with allow_unverified_dev_chunks=False and "
                "offline_evaluation_mode=True to evaluate verified candidate chunks."
            )

        # Confirm retriever contains indexed candidate chunks
        chunk_count = (
            retriever.indexed_chunk_count
            if isinstance(retriever, BM25Retriever)
            else retriever.bm25_retriever.indexed_chunk_count
        )
        if chunk_count == 0:
            raise ValueError(
                "Retriever has 0 indexed chunks. Ensure chunks were passed and "
                "offline_evaluation_mode=True was specified."
            )

        self._retriever = retriever
        self._top_k = top_k

    @property
    def retriever(self) -> BM25Retriever | HybridRetriever:
        """The underlying retriever instance."""
        return self._retriever

    @property
    def top_k(self) -> int:
        """Configured evaluation top-k cutoff."""
        return self._top_k

    def evaluate_question(
        self,
        question: EvalQuestion,
        top_k: int | None = None,
    ) -> QuestionEvaluationResult:
        """Evaluate a single question against the retriever.

        Args:
            question: Ground-truth EvalQuestion instance.
            top_k: Optional rank cutoff overriding the default top_k.

        Returns:
            QuestionEvaluationResult with metrics and retrieved citations.

        Raises:
            TypeError: If question is not an EvalQuestion.
            ValueError: If top_k is invalid.
        """
        if not isinstance(question, EvalQuestion):
            raise TypeError(f"question must be an EvalQuestion, got {type(question).__name__}.")

        k = self._top_k if top_k is None else top_k
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {k}.")

        raw_results = self._retriever.search(query=question.question, top_k=k)

        citations: list[RetrievedChunkCitation] = []
        for res in raw_results:
            text_snippet = res.chunk.text.replace("\n", " ").strip()
            if len(text_snippet) > 160:
                text_snippet = text_snippet[:157] + "..."

            citations.append(
                RetrievedChunkCitation(
                    chunk_id=res.chunk.chunk_id,
                    document_id=res.chunk.document_id,
                    page_number=res.chunk.page_number,
                    rank=res.rank,
                    score=float(res.score),
                    text_snippet=text_snippet,
                )
            )

        if not question.is_answerable:
            return QuestionEvaluationResult(
                question_id=question.question_id,
                question=question.question,
                is_answerable=False,
                expected_pages=[],
                retrieved_chunks=citations,
                hit_at_k=False,
                reciprocal_rank=0.0,
                retrieved_expected_pages=[],
                page_recall_at_k=0.0,
            )

        expected_set = set(question.expected_pages)
        first_hit_rank: int | None = None
        matching_pages: set[int] = set()

        for cit in citations:
            if cit.page_number in expected_set:
                matching_pages.add(cit.page_number)
                if first_hit_rank is None:
                    first_hit_rank = cit.rank

        hit_at_k = first_hit_rank is not None
        reciprocal_rank = 1.0 / first_hit_rank if first_hit_rank is not None else 0.0
        retrieved_expected = sorted(matching_pages)
        page_recall = len(matching_pages) / len(expected_set) if expected_set else 0.0

        return QuestionEvaluationResult(
            question_id=question.question_id,
            question=question.question,
            is_answerable=True,
            expected_pages=question.expected_pages,
            retrieved_chunks=citations,
            hit_at_k=hit_at_k,
            reciprocal_rank=round(reciprocal_rank, 4),
            retrieved_expected_pages=retrieved_expected,
            page_recall_at_k=round(page_recall, 4),
        )

    def evaluate_dataset(
        self,
        dataset: EvalDataset,
        top_k: int | None = None,
    ) -> RetrievalEvaluationReport:
        """Evaluate an entire dataset and aggregate retrieval performance metrics.

        Args:
            dataset: The EvalDataset instance to evaluate.
            top_k: Optional rank cutoff overriding instance default.

        Returns:
            Aggregated RetrievalEvaluationReport.

        Raises:
            TypeError: If dataset is not an EvalDataset.
            ValueError: If dataset contains no questions.
        """
        if not isinstance(dataset, EvalDataset):
            raise TypeError(f"dataset must be an EvalDataset, got {type(dataset).__name__}.")

        if not dataset.questions:
            raise ValueError("Evaluation dataset contains no questions.")

        k = self._top_k if top_k is None else top_k
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {k}.")

        question_results: list[QuestionEvaluationResult] = []
        for q in dataset.questions:
            question_results.append(self.evaluate_question(q, top_k=k))

        answerable = [r for r in question_results if r.is_answerable]
        unanswerable = [r for r in question_results if not r.is_answerable]

        if answerable:
            mean_hit_rate = sum(1.0 for r in answerable if r.hit_at_k) / len(answerable)
            mean_mrr = sum(r.reciprocal_rank for r in answerable) / len(answerable)
            mean_page_recall = sum(r.page_recall_at_k for r in answerable) / len(answerable)
        else:
            mean_hit_rate = 0.0
            mean_mrr = 0.0
            mean_page_recall = 0.0

        unanswerable_with_results = sum(1 for r in unanswerable if len(r.retrieved_chunks) > 0)
        unanswerable_notes: list[dict[str, Any]] = []
        for r in unanswerable:
            top_citation = r.retrieved_chunks[0] if r.retrieved_chunks else None
            unanswerable_notes.append(
                {
                    "question_id": r.question_id,
                    "question": r.question,
                    "chunks_retrieved": len(r.retrieved_chunks),
                    "top_score": top_citation.score if top_citation else 0.0,
                    "top_chunk_id": top_citation.chunk_id if top_citation else None,
                    "top_page_number": top_citation.page_number if top_citation else None,
                    "observation": (
                        "Superficial lexical/semantic token overlap detected; "
                        "document does not contain sufficient answer evidence."
                        if top_citation
                        else "No passages retrieved."
                    ),
                }
            )

        retriever_name = type(self._retriever).__name__
        eval_mode = (
            "offline_candidate_evaluation"
            if getattr(self._retriever, "offline_evaluation_mode", False)
            else "production_search_index"
        )

        return RetrievalEvaluationReport(
            dataset_id=dataset.dataset_id,
            retriever_name=retriever_name,
            evaluation_mode=eval_mode,
            top_k=k,
            total_questions=len(dataset.questions),
            answerable_questions=len(answerable),
            unanswerable_questions=len(unanswerable),
            hit_rate_at_k=round(mean_hit_rate, 4),
            mean_reciprocal_rank_at_k=round(mean_mrr, 4),
            mean_page_recall_at_k=round(mean_page_recall, 4),
            unanswerable_queries_with_results=unanswerable_with_results,
            results=question_results,
            unanswerable_retrieval_notes=unanswerable_notes,
        )

    @staticmethod
    def load_dataset(dataset_path: str | Path) -> EvalDataset:
        """Load and validate an evaluation dataset from a JSON file.

        Args:
            dataset_path: Path to dataset JSON file.

        Returns:
            Validated EvalDataset instance.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If JSON is malformed or invalid according to schema.
        """
        path = Path(dataset_path)
        if not path.is_file():
            raise FileNotFoundError(f"Evaluation dataset file not found: {path}")

        try:
            content = path.read_text(encoding="utf-8")
            data = json.loads(content)
        except json.JSONDecodeError as err:
            raise ValueError(f"Malformed JSON in evaluation dataset '{path}': {err}") from err

        try:
            return EvalDataset.model_validate(data)
        except Exception as err:
            raise ValueError(
                f"Evaluation dataset schema validation failed for '{path}': {err}"
            ) from err

    @staticmethod
    def save_report(report: RetrievalEvaluationReport, output_path: str | Path) -> None:
        """Deterministically save an evaluation report to a JSON file.

        Args:
            report: The RetrievalEvaluationReport to serialize.
            output_path: Target path for the output JSON file.

        Raises:
            TypeError: If report is not a RetrievalEvaluationReport.
            OSError: If writing to the file fails.
        """
        if not isinstance(report, RetrievalEvaluationReport):
            raise TypeError(
                f"report must be a RetrievalEvaluationReport, got {type(report).__name__}."
            )

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        json_str = report.model_dump_json(indent=2) + "\n"

        # Atomic write via temporary file
        fd, tmp_path = tempfile.mkstemp(dir=target.parent, prefix="eval_report_", suffix=".tmp")
        try:
            with open(fd, "w", encoding="utf-8") as f:
                f.write(json_str)
            os.replace(tmp_path, target)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise


def run_evaluation(
    chunks: Sequence[DocumentChunk],
    dataset: EvalDataset,
    top_k: int = 5,
    manifest_path: str | Path | None = None,
) -> RetrievalEvaluationReport:
    """Convenience function to run BM25 evaluation over candidate chunks.

    Args:
        chunks: Verified candidate chunks from offline document ingestion.
        dataset: Loaded ground-truth evaluation dataset.
        top_k: Evaluation top-k cutoff (default 5).
        manifest_path: Optional path to document manifest JSON.

    Returns:
        Aggregated RetrievalEvaluationReport.
    """
    data_dir = Path(manifest_path).resolve().parent if manifest_path else None
    loader = ManifestLoader(data_dir=data_dir)
    registry = loader.load_manifest(manifest_path=manifest_path)

    bm25 = BM25Retriever(
        chunks=chunks,
        document_registry=registry,
        allow_unverified_dev_chunks=False,
        offline_evaluation_mode=True,
    )

    evaluator = RetrievalEvaluator(retriever=bm25, top_k=top_k)
    return evaluator.evaluate_dataset(dataset)


def main() -> int:
    """CLI entrypoint for running the retrieval evaluation harness."""
    parser = argparse.ArgumentParser(description="ArogyaSaathi Retrieval Evaluation Harness")
    parser.add_argument(
        "--chunks-path",
        default="data/processed/iphs_2022_shc_hwc_uhwc_chunks.jsonl",
        help="Path to processed JSONL chunks artifact",
    )
    parser.add_argument(
        "--dataset-path",
        default="data/evaluation/retrieval_eval_dataset.json",
        help="Path to evaluation dataset JSON",
    )
    parser.add_argument(
        "--manifest-path",
        default="data/document_manifest.json",
        help="Path to document manifest JSON",
    )
    parser.add_argument(
        "--output-path",
        default="data/evaluation/reports/bm25_evaluation_report.json",
        help="Path to write evaluation report JSON",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-K cutoff for retrieval evaluation (default: 5)",
    )

    args = parser.parse_args()

    chunks_path = Path(args.chunks_path)
    if not chunks_path.is_file():
        print(f"Error: Chunks file not found at '{chunks_path}'.", file=sys.stderr)
        return 1

    dataset_path = Path(args.dataset_path)
    if not dataset_path.is_file():
        print(f"Error: Dataset file not found at '{dataset_path}'.", file=sys.stderr)
        return 1

    try:
        from app.ingestion.ingestion_pipeline import deserialize_chunks_from_jsonl

        chunks = deserialize_chunks_from_jsonl(chunks_path)
        dataset = RetrievalEvaluator.load_dataset(dataset_path)

        report = run_evaluation(
            chunks=chunks,
            dataset=dataset,
            top_k=args.top_k,
            manifest_path=args.manifest_path,
        )

        if args.output_path:
            RetrievalEvaluator.save_report(report, args.output_path)
            print(f"Report written to: {args.output_path}")

        print("\n=== Retrieval Evaluation Summary ===")
        print(f"Dataset ID:                {report.dataset_id}")
        print(f"Retriever:                 {report.retriever_name}")
        print(f"Evaluation Mode:           {report.evaluation_mode}")
        print(f"Top-K Cutoff:              {report.top_k}")
        print(f"Total Questions:           {report.total_questions}")
        print(f"Answerable Questions:      {report.answerable_questions}")
        print(f"Unanswerable Questions:    {report.unanswerable_questions}")
        print(f"HitRate@{report.top_k} (Any Hit):     {report.hit_rate_at_k * 100:.2f}%")
        print(f"MRR@{report.top_k}:                    {report.mean_reciprocal_rank_at_k:.4f}")
        print(f"Mean Page Recall@{report.top_k}:       {report.mean_page_recall_at_k * 100:.2f}%")
        print(
            f"Unanswerable with Hits:    {report.unanswerable_queries_with_results} / {report.unanswerable_questions}"
        )
        return 0
    except Exception as err:
        print(f"\nEvaluation failed: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
