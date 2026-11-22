"""ArogyaSaathi Deterministic BM25 Keyword Retrieval Component.

Provides offline, lexical keyword retrieval over DocumentChunk objects using
Okapi BM25 ranking with deterministic Unicode/Devanagari tokenization and strict
provenance preservation.

IMPORTANT GOVERNANCE AND TRUST PRINCIPLES:
1. Lexical BM25 retrieval matches surface keywords; it does NOT provide
   semantic comprehension, clinical reasoning, or medical verification.
2. Unverified, unindexed, or synthetic documents are strictly excluded from
   retrieval by default to prevent unauthorized guidance from reaching users.
3. Development/testing opt-in (allow_unverified_dev_chunks=True) permits
   experimental testing with explicit warnings, but NEVER marks unverified
   content as verified or alters source provenance.
4. BM25 ranking and tie-breaking are deterministic across runs.
"""

import logging
import math
import unicodedata
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from app.schemas.documents import DocumentChunk, DocumentRegistry
from app.schemas.retrieval import BM25SearchResult

logger = logging.getLogger(__name__)


def tokenize(text: str) -> list[str]:
    """Tokenize text deterministically for multilingual keyword retrieval.

    Extracts word tokens from English, Hindi, and Marathi text using Unicode
    character category classification.

    Tokenization rules:
    - Text is normalized to Unicode NFC (Canonical Decomposition followed by
      Canonical Composition) to ensure uniform representation of Devanagari
      vowel signs, viramas, and conjuncts.
    - Characters belonging to Unicode categories 'L' (letters), 'N' (numbers),
      and 'M' (combining marks: Devanagari matras, halants, anusvaras, and nuktas)
      are preserved and grouped into continuous tokens.
    - Cased characters (Latin/English) are converted to lowercase.
    - All punctuation, symbols, whitespace, and Devanagari dandas ('।' and '॥')
      serve as token delimiters and are excluded from tokens.

    LIMITATION NOTICE:
    This tokenizer performs deterministic surface-form tokenization. It does NOT
    perform morphological analysis, Devanagari stemming, lemmatization, or
    cross-lingual translation. It makes no claim of semantic language understanding.

    Args:
        text: The input text to tokenize.

    Returns:
        A list of normalized string tokens.

    Raises:
        TypeError: If input text is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"Input text must be a string, got {type(text).__name__}.")

    if not text:
        return []

    normalized = unicodedata.normalize("NFC", text)
    tokens: list[str] = []
    current_token: list[str] = []

    for char in normalized:
        cat = unicodedata.category(char)
        # Keep letters (L), numbers (N), and combining marks (M)
        if cat.startswith(("L", "N", "M")):
            current_token.append(char.lower())
        else:
            if current_token:
                tokens.append("".join(current_token))
                current_token = []

    if current_token:
        tokens.append("".join(current_token))

    return tokens


class RobustBM25Okapi(BM25Okapi):  # type: ignore[misc]
    """BM25Okapi extension guaranteeing non-negative IDF scores.

    DESIGN & COMPATIBILITY RATIONALE:
    Standard rank_bm25.BM25Okapi uses the Robertson / Spärck Jones formula:
        IDF(q) = ln((N - n + 0.5) / (n + 0.5))
    with an attempted floor at eps = epsilon * average_idf. In small, domain-specific,
    or curated corpora where key vocabulary terms appear across a majority of documents,
    average_idf can be negative or zero, causing BM25Okapi to assign negative relevance
    scores to matching chunks.

    To eliminate negative scores while preserving BM25 ranking dynamics, this class
    implements the standard Lucene / Terrier non-negative IDF formula:
        IDF(q) = ln(1.0 + (N - n + 0.5) / (n + 0.5))

    INTERNAL METHOD OVERRIDE NOTICE:
    rank_bm25 (0.2.2) does not expose a public IDF strategy or callable hook;
    its class hierarchy (BM25, BM25Okapi, BM25L, BM25Plus) is architected to
    specialize scoring by overriding the protected `_calc_idf(self, nd)` method.
    This override is deliberately isolated to this small, focused subclass.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        """Calculate strictly non-negative IDF values for each vocabulary term."""
        for word, freq in nd.items():
            idf = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            self.idf[word] = idf


DEFAULT_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "what",
        "how",
        "many",
        "much",
        "is",
        "are",
        "the",
        "for",
        "at",
        "under",
        "a",
        "an",
        "of",
        "in",
        "and",
        "to",
        "has",
        "had",
        "have",
        "my",
        "me",
        "since",
        "been",
        "with",
        "iphs",
        "2022",
        "guidelines",
    }
)


class BM25Retriever:
    """Deterministic, offline BM25 keyword retriever for DocumentChunk objects.

    Provides safe lexical search over verified public-health guidance chunks with:
    - Unicode NFC Devanagari and English tokenization.
    - Deterministic query normalization filtering conversational stopwords and framing tokens.
    - Strict verification filtering (unverified/synthetic chunks excluded by default).
    - Complete cross-validation against DocumentRegistry when provided.
    - Stable, deterministic tie-breaking.
    - Safe duplicate chunk ID handling with validation on conflicting data.
    - Complete provenance preservation and independent result immutability.

    PROVENANCE AUTHENTICATION NOTICE:
    When initialized without a DocumentRegistry (document_registry=None), the
    retriever cannot independently authenticate manually supplied provenance
    flags (e.g. detect a forged source URL or mismatched title). In that mode,
    it verifies internal chunk consistency only. For production verification,
    always supply a validated DocumentRegistry.
    """

    def __init__(
        self,
        chunks: Sequence[DocumentChunk] | None = None,
        *,
        document_registry: DocumentRegistry | None = None,
        allow_unverified_dev_chunks: bool = False,
        k1: float = 1.5,
        b: float = 0.75,
        offline_evaluation_mode: bool = False,
        normalize_query: bool = True,
        query_stopwords: frozenset[str] | set[str] | None = None,
    ) -> None:
        """Initialize the BM25 retriever.

        Args:
            chunks: Optional initial collection of DocumentChunk objects to index.
            document_registry: Optional DocumentRegistry for cross-verifying document status.
            allow_unverified_dev_chunks: Explicit development/test opt-in flag. When False
                (default), only official, verified, indexed chunks are included. When True,
                unverified or synthetic chunks may be indexed for testing, but a prominent
                warning is logged and source verification attributes remain unmutated.
            k1: BM25 term frequency saturation parameter (default 1.5).
            b: BM25 document length normalization parameter (default 0.75).
            offline_evaluation_mode: Explicit flag for offline candidate evaluation of
                verified chunks before production index-store promotion. Requires
                allow_unverified_dev_chunks=False and enforces all verification checks.
            normalize_query: Whether to filter conversational stopwords and document-level
                framing tokens from search queries before scoring (default True).
            query_stopwords: Optional custom set of stopwords to filter. Defaults to
                DEFAULT_QUERY_STOPWORDS when normalize_query=True.

        Raises:
            TypeError: If input arguments have invalid types.
            ValueError: If k1, b, or mode flags are invalid.
        """
        if not isinstance(allow_unverified_dev_chunks, bool):
            raise TypeError(
                f"allow_unverified_dev_chunks must be a bool, got {type(allow_unverified_dev_chunks).__name__}."
            )
        if not isinstance(offline_evaluation_mode, bool):
            raise TypeError(
                f"offline_evaluation_mode must be a bool, got {type(offline_evaluation_mode).__name__}."
            )
        if allow_unverified_dev_chunks and offline_evaluation_mode:
            raise ValueError(
                "Cannot enable both allow_unverified_dev_chunks and offline_evaluation_mode. "
                "allow_unverified_dev_chunks is for development testing with arbitrary/synthetic chunks, "
                "while offline_evaluation_mode is for evaluating verified candidate chunks prior to index promotion."
            )
        if document_registry is not None and not isinstance(document_registry, DocumentRegistry):
            raise TypeError(
                f"document_registry must be a DocumentRegistry or None, got {type(document_registry).__name__}."
            )
        if not isinstance(normalize_query, bool):
            raise TypeError(
                f"normalize_query must be a bool, got {type(normalize_query).__name__}."
            )
        if query_stopwords is not None and not isinstance(query_stopwords, (set, frozenset)):
            raise TypeError(
                f"query_stopwords must be a set or frozenset, got {type(query_stopwords).__name__}."
            )
        if isinstance(k1, bool) or not isinstance(k1, (int, float)) or k1 < 0.0:
            raise ValueError(f"k1 must be a non-negative number, got {k1}.")
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not (0.0 <= b <= 1.0):
            raise ValueError(f"b must be a number between 0.0 and 1.0, got {b}.")

        self._document_registry = document_registry
        self._allow_unverified_dev_chunks = allow_unverified_dev_chunks
        self._offline_evaluation_mode = offline_evaluation_mode
        self._k1 = float(k1)
        self._b = float(b)
        self._normalize_query = normalize_query
        self._query_stopwords: frozenset[str] = (
            frozenset(query_stopwords) if query_stopwords is not None else DEFAULT_QUERY_STOPWORDS
        )

        self._indexed_chunks: list[DocumentChunk] = []
        self._indexed_chunks_by_id: dict[str, DocumentChunk] = {}
        self._tokenized_corpus: list[list[str]] = []
        self._vocabulary: set[str] = set()
        self._bm25: RobustBM25Okapi | None = None

        if self._allow_unverified_dev_chunks:
            logger.warning(
                "DEVELOPMENT OPT-IN ACTIVE: allow_unverified_dev_chunks=True. "
                "Unverified, unindexed, or synthetic chunks may be indexed for testing. "
                "These chunks MUST NOT be treated as official verified public-health guidance."
            )
        elif self._offline_evaluation_mode:
            logger.info(
                "OFFLINE EVALUATION MODE ACTIVE: Evaluating verified candidate chunks prior to "
                "production index promotion. Production trust status remains unindexed."
            )

        if chunks is not None:
            self.index_chunks(chunks)

    @property
    def indexed_chunk_count(self) -> int:
        """Total number of unique, trusted DocumentChunks currently indexed."""
        return len(self._indexed_chunks)

    @property
    def vocabulary_size(self) -> int:
        """Total number of unique terms in the indexed corpus."""
        return len(self._vocabulary)

    @property
    def allow_unverified_dev_chunks(self) -> bool:
        """Whether development/test mode for unverified chunks is active."""
        return self._allow_unverified_dev_chunks

    @property
    def offline_evaluation_mode(self) -> bool:
        """Whether explicitly labelled offline candidate evaluation mode is active."""
        return self._offline_evaluation_mode

    @property
    def document_registry(self) -> DocumentRegistry | None:
        """Associated DocumentRegistry, if configured."""
        return self._document_registry

    @property
    def normalize_query(self) -> bool:
        """Whether query normalization is active."""
        return self._normalize_query

    @property
    def query_stopwords(self) -> frozenset[str]:
        """Stopwords filtered during query normalization."""
        return self._query_stopwords

    def _is_chunk_trusted(self, chunk: DocumentChunk) -> bool:
        """Check whether a chunk satisfies production trust and verification requirements.

        In production (allow_unverified_dev_chunks=False, offline_evaluation_mode=False):
        - The chunk must be marked as official (not synthetic).
        - The chunk must be marked as verified.
        - The chunk must be marked as indexed.
        - If a document_registry is configured, the parent document must exist,
          be verified, be indexed, not be synthetic, and all chunk provenance fields
          (document_id, document_title, source_url, official, verified, indexed)
          must strictly match the registered document.

        In development opt-in mode (allow_unverified_dev_chunks=True):
        - Any valid DocumentChunk is accepted for testing without mutating metadata.

        In offline evaluation mode (offline_evaluation_mode=True):
        - The chunk must still be official (never synthetic).
        - The chunk must still be verified against an authoritative source.
        - If document_registry is configured, parent document must exist, be official,
          be verified, and match chunk provenance (title, URL).
        - The chunk is NOT required to have is_indexed=True, enabling evaluation of
          candidate chunks prior to production index-store promotion, without mutating
          or falsely claiming production indexing status.
        """
        if self._allow_unverified_dev_chunks:
            return True

        if not chunk.is_official_document:
            return False
        if not chunk.is_verified:
            return False

        if not self._offline_evaluation_mode and not chunk.is_indexed:
            return False

        if self._document_registry is not None:
            doc = self._document_registry.get_document(chunk.document_id)
            if doc is None:
                logger.warning(
                    "Excluding chunk '%s': document_id '%s' not registered.",
                    chunk.chunk_id,
                    chunk.document_id,
                )
                return False

            if doc.is_synthetic_demo or chunk.is_official_document != doc.is_official_document:
                logger.warning(
                    "Excluding chunk '%s': official/synthetic status mismatch with registry document '%s'.",
                    chunk.chunk_id,
                    chunk.document_id,
                )
                return False

            if not doc.is_verified or chunk.is_verified != doc.is_verified:
                logger.warning(
                    "Excluding chunk '%s': verification status mismatch with registry document '%s'.",
                    chunk.chunk_id,
                    chunk.document_id,
                )
                return False

            if not self._offline_evaluation_mode:
                if not doc.is_indexed or chunk.is_indexed != doc.is_indexed:
                    logger.warning(
                        "Excluding chunk '%s': indexing status mismatch with registry document '%s'.",
                        chunk.chunk_id,
                        chunk.document_id,
                    )
                    return False
            else:
                if chunk.is_indexed != doc.is_indexed:
                    logger.warning(
                        "Excluding chunk '%s': chunk indexing flag (%s) does not match registry document '%s' (%s).",
                        chunk.chunk_id,
                        chunk.is_indexed,
                        chunk.document_id,
                        doc.is_indexed,
                    )
                    return False

            if chunk.document_title != doc.title:
                logger.warning(
                    "Excluding chunk '%s': document title mismatch (chunk: '%s', doc: '%s').",
                    chunk.chunk_id,
                    chunk.document_title,
                    doc.title,
                )
                return False

            if chunk.source_url != doc.authoritative_source_url:
                logger.warning(
                    "Excluding chunk '%s': source URL mismatch (chunk: '%s', doc: '%s').",
                    chunk.chunk_id,
                    chunk.source_url,
                    doc.authoritative_source_url,
                )
                return False

        return True

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Index a collection of DocumentChunk objects into the BM25 retrieval index.

        Deduplicates identical chunks by chunk_id, raises ValueError on conflicting
        duplicate chunk_ids with differing text or provenance, applies trust filtering,
        tokenizes chunk texts, and builds the BM25 scoring model. Does not mutate source chunks.

        Args:
            chunks: Sequence of DocumentChunk objects to index.

        Returns:
            The number of newly indexed chunks.

        Raises:
            TypeError: If chunks is not a sequence or contains non-DocumentChunk items.
            ValueError: If conflicting duplicate chunk IDs are detected.
        """
        if isinstance(chunks, str) or not isinstance(chunks, (list, tuple, Sequence)):
            raise TypeError(
                f"chunks must be a sequence of DocumentChunk, got {type(chunks).__name__}."
            )

        seen_in_batch: dict[str, DocumentChunk] = {}
        new_chunks: list[DocumentChunk] = []
        new_tokens_list: list[list[str]] = []

        for idx, chunk in enumerate(chunks):
            if not isinstance(chunk, DocumentChunk):
                raise TypeError(
                    f"Item at index {idx} in chunks is not a DocumentChunk, got {type(chunk).__name__}."
                )

            # Check if this chunk_id was already seen in the retriever's index or in this batch
            existing_chunk = self._indexed_chunks_by_id.get(chunk.chunk_id) or seen_in_batch.get(
                chunk.chunk_id
            )

            if existing_chunk is not None:
                if existing_chunk == chunk:
                    logger.info(
                        "Deduplicating identical chunk '%s'. Skipping duplicate chunk.",
                        chunk.chunk_id,
                    )
                    continue
                raise ValueError(
                    f"Conflicting duplicate chunk detected for chunk_id '{chunk.chunk_id}'. "
                    f"Existing chunk from document '{existing_chunk.document_id}' (page {existing_chunk.page_number}) "
                    f"differs in text or provenance from incoming chunk from document '{chunk.document_id}' (page {chunk.page_number})."
                )

            if not self._is_chunk_trusted(chunk):
                logger.debug(
                    "Excluding untrusted chunk '%s' (official=%s, verified=%s, indexed=%s).",
                    chunk.chunk_id,
                    chunk.is_official_document,
                    chunk.is_verified,
                    chunk.is_indexed,
                )
                continue

            seen_in_batch[chunk.chunk_id] = chunk
            tokens = tokenize(chunk.text)
            new_chunks.append(chunk)
            new_tokens_list.append(tokens)

        if not new_chunks and not self._indexed_chunks:
            self._bm25 = None
            return 0

        for chunk in new_chunks:
            self._indexed_chunks_by_id[chunk.chunk_id] = chunk

        self._indexed_chunks.extend(new_chunks)
        self._tokenized_corpus.extend(new_tokens_list)

        # Update vocabulary
        for tokens in new_tokens_list:
            self._vocabulary.update(tokens)

        # Re-initialize BM25 model with all indexed chunks
        # Only build BM25 if there is at least one non-empty document token list
        # to prevent ZeroDivisionError in rank_bm25 on all-empty tokens
        has_usable_tokens = any(len(toks) > 0 for toks in self._tokenized_corpus)
        if has_usable_tokens and len(self._tokenized_corpus) > 0:
            self._bm25 = RobustBM25Okapi(
                self._tokenized_corpus,
                k1=self._k1,
                b=self._b,
            )
        else:
            self._bm25 = None

        return len(new_chunks)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> list[BM25SearchResult]:
        """Search the indexed chunks using BM25 keyword matching.

        Args:
            query: The search query string (English, Hindi, Marathi, etc.).
            top_k: Maximum number of ranked results to return (default 5).
            score_threshold: Minimum BM25 score required for a result to be included (default 0.0).

        Returns:
            A list of ranked BM25SearchResult objects ordered from highest to lowest score.
            Ties are broken deterministically by (document_id, page_number, chunk_index, chunk_id).
            Returns an empty list if the query is blank, contains no usable tokens,
            the corpus is empty, or no matches exceed score_threshold.
            Each result contains an independent deep copy of the chunk to prevent mutation.

        Raises:
            TypeError: If query is not a string, top_k is not an int, or score_threshold is invalid.
            ValueError: If top_k <= 0 or score_threshold < 0.0.
        """
        if not isinstance(query, str):
            raise TypeError(f"Search query must be a string, got {type(query).__name__}.")

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}.")

        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")

        if isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float)):
            raise TypeError(
                f"score_threshold must be a float or int, got {type(score_threshold).__name__}."
            )

        if score_threshold < 0.0:
            raise ValueError(f"score_threshold must be non-negative, got {score_threshold}.")

        # Handle blank query or empty corpus
        if not query.strip() or self._bm25 is None or not self._indexed_chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        if self._normalize_query:
            filtered = [t for t in query_tokens if t not in self._query_stopwords]
            if filtered:
                query_tokens = filtered
            # Plural / singular normalization against corpus vocabulary
            normalized_tokens: list[str] = []
            for t in query_tokens:
                if t in self._vocabulary:
                    normalized_tokens.append(t)
                elif t.endswith("es") and len(t) > 4 and t[:-2] in self._vocabulary:
                    normalized_tokens.append(t[:-2])
                elif t.endswith("s") and len(t) > 3 and t[:-1] in self._vocabulary:
                    normalized_tokens.append(t[:-1])
                else:
                    normalized_tokens.append(t)
            query_tokens = normalized_tokens

        # If none of the query tokens exist in the corpus vocabulary, return empty
        if not any(token in self._vocabulary for token in query_tokens):
            return []

        scores = self._bm25.get_scores(query_tokens)

        # Collect candidate matches exceeding score_threshold
        candidates: list[tuple[float, DocumentChunk]] = []
        for idx, chunk in enumerate(self._indexed_chunks):
            score = float(scores[idx])
            if score > score_threshold:
                candidates.append((score, chunk))

        if not candidates:
            return []

        # Deterministic sorting:
        # 1. Higher score first (-score)
        # 2. Document ID alphabetically
        # 3. Page number ascending
        # 4. Chunk index ascending
        # 5. Chunk ID alphabetically
        candidates.sort(
            key=lambda item: (
                -item[0],
                item[1].document_id,
                item[1].page_number,
                item[1].chunk_index,
                item[1].chunk_id,
            )
        )

        top_candidates = candidates[:top_k]

        return [
            BM25SearchResult(
                chunk=chunk.model_copy(deep=True),
                score=max(0.0, score),
                rank=rank_idx,
            )
            for rank_idx, (score, chunk) in enumerate(top_candidates, start=1)
        ]
