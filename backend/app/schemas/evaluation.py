"""ArogyaSaathi Retrieval Evaluation Schemas.

Defines typed schemas for retrieval evaluation datasets, ground-truth questions,
per-query evaluation results, and aggregated evaluation reports.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.documents import FacilityTier


class EvalQuestion(BaseModel):
    """Ground-truth evaluation question grounded in official source documentation.

    Attributes:
        question_id: Stable, unique identifier for the question.
        question: The user query string to be evaluated.
        is_answerable: Whether the official document contains sufficient evidence to answer.
        expected_pages: List of 1-based PDF page numbers containing relevant evidence.
            Must be non-empty for answerable questions, and empty for unanswerable questions.
        evidence_explanation: Short explanation of expected evidence or rationale why
            the document is insufficient.
        facility_scope: Optional list of applicable healthcare facility scopes.
        domain: Healthcare or governance topic domain (e.g. maternal_care, medicines).
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
    )

    question_id: str = Field(..., min_length=1, description="Unique question identifier.")
    question: str = Field(..., min_length=1, description="Evaluation user query.")
    is_answerable: bool = Field(
        ...,
        description="Whether official documentation contains sufficient evidence to answer.",
    )
    expected_pages: list[int] = Field(
        default_factory=list,
        description="One-based page numbers containing relevant evidence.",
    )
    evidence_explanation: str = Field(
        ...,
        min_length=1,
        description="Explanation of expected evidence or reason for insufficiency.",
    )
    facility_scope: list[FacilityTier] = Field(
        default_factory=list,
        description="Applicable facility scopes for the question.",
    )
    domain: str = Field(..., min_length=1, description="Healthcare topic domain.")

    @field_validator("expected_pages")
    @classmethod
    def validate_pages_positive(cls, pages: list[int]) -> list[int]:
        """Ensure all expected page numbers are positive integers."""
        for p in pages:
            if not isinstance(p, int) or isinstance(p, bool) or p <= 0:
                raise ValueError(f"Expected page numbers must be positive integers, got {p}.")
        return sorted(set(pages))

    @model_validator(mode="after")
    def validate_answerable_consistency(self) -> "EvalQuestion":
        """Verify consistency between is_answerable flag and expected_pages list."""
        if self.is_answerable and not self.expected_pages:
            raise ValueError(
                f"Question '{self.question_id}' is marked answerable but expected_pages is empty."
            )
        if not self.is_answerable and self.expected_pages:
            raise ValueError(
                f"Question '{self.question_id}' is marked unanswerable but expected_pages is not empty: {self.expected_pages}."
            )
        return self


class EvalDataset(BaseModel):
    """Collection of ground-truth evaluation questions for retrieval assessment."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
    )

    dataset_id: str = Field(..., min_length=1, description="Dataset identifier.")
    description: str = Field(..., min_length=1, description="Description of the dataset.")
    target_document_id: str = Field(
        ...,
        min_length=1,
        description="Identifier of the target document manifest entry.",
    )
    questions: list[EvalQuestion] = Field(
        ...,
        description="List of ground-truth evaluation questions.",
    )

    @field_validator("questions")
    @classmethod
    def validate_unique_question_ids(cls, questions: list[EvalQuestion]) -> list[EvalQuestion]:
        """Ensure all question IDs within the dataset are unique."""
        seen: set[str] = set()
        for q in questions:
            if q.question_id in seen:
                raise ValueError(f"Duplicate question_id '{q.question_id}' in evaluation dataset.")
            seen.add(q.question_id)
        return questions

    @property
    def total_count(self) -> int:
        """Total number of questions in dataset."""
        return len(self.questions)

    @property
    def answerable_count(self) -> int:
        """Total number of answerable questions."""
        return sum(1 for q in self.questions if q.is_answerable)

    @property
    def unanswerable_count(self) -> int:
        """Total number of unanswerable questions."""
        return sum(1 for q in self.questions if not q.is_answerable)


class RetrievedChunkCitation(BaseModel):
    """Provenance and rank citation for a chunk retrieved during evaluation."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=False,
        frozen=True,
    )

    chunk_id: str = Field(..., description="Unique ID of the retrieved chunk.")
    document_id: str = Field(..., description="Source document ID.")
    page_number: int = Field(..., ge=1, description="One-based source page number.")
    rank: int = Field(..., ge=1, description="Rank within retrieved results (1 = top match).")
    score: float = Field(..., description="Retriever relevance score.")
    text_snippet: str = Field(..., description="Excerpt of retrieved chunk text.")


class QuestionEvaluationResult(BaseModel):
    """Evaluation result and metric breakdown for a single evaluation query."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=False,
        frozen=True,
    )

    question_id: str = Field(..., description="Evaluated question ID.")
    question: str = Field(..., description="Query text.")
    is_answerable: bool = Field(..., description="Whether query was answerable.")
    expected_pages: list[int] = Field(..., description="Expected source page numbers.")
    retrieved_chunks: list[RetrievedChunkCitation] = Field(
        default_factory=list,
        description="Ranked chunks retrieved for this question.",
    )
    hit_at_k: bool = Field(
        ...,
        description="Whether at least one expected page appeared in top-k results.",
    )
    reciprocal_rank: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Reciprocal rank of first matching expected page (0.0 if no match).",
    )
    retrieved_expected_pages: list[int] = Field(
        default_factory=list,
        description="Subset of expected pages that appeared in top-k results.",
    )
    page_recall_at_k: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Fraction of expected pages present in top-k results.",
    )


class RetrievalEvaluationReport(BaseModel):
    """Aggregated retrieval evaluation report across an evaluation dataset."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=False,
        frozen=True,
    )

    dataset_id: str = Field(..., description="Evaluation dataset ID.")
    retriever_name: str = Field(..., description="Name of the evaluated retriever class.")
    evaluation_mode: str = Field(
        ...,
        description="Evaluation trust mode (e.g., offline_candidate_evaluation).",
    )
    top_k: int = Field(..., ge=1, description="Configured top-k rank cutoff.")
    total_questions: int = Field(..., ge=0, description="Total queries evaluated.")
    answerable_questions: int = Field(..., ge=0, description="Count of answerable queries.")
    unanswerable_questions: int = Field(..., ge=0, description="Count of unanswerable queries.")
    hit_rate_at_k: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Mean HitRate@k (at least one expected page hit) across answerable queries.",
    )
    mean_reciprocal_rank_at_k: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Mean Reciprocal Rank (MRR@k) across answerable queries.",
    )
    mean_page_recall_at_k: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Mean page-level coverage recall across answerable queries.",
    )
    unanswerable_queries_with_results: int = Field(
        ...,
        ge=0,
        description="Number of unanswerable queries that retrieved non-empty results.",
    )
    results: list[QuestionEvaluationResult] = Field(
        default_factory=list,
        description="Detailed result for each evaluated query.",
    )
    unanswerable_retrieval_notes: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Audit observations of passages retrieved for unanswerable queries.",
    )


__all__ = [
    "EvalDataset",
    "EvalQuestion",
    "QuestionEvaluationResult",
    "RetrievalEvaluationReport",
    "RetrievedChunkCitation",
]
