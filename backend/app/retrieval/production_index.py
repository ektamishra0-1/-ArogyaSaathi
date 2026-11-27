"""Production Document Indexing and Promotion Layer for ArogyaSaathi.

Wires authentic, verified Indian Public Health Standards (IPHS) documents
into the active production retrieval engine with complete provenance preservation.

SAFETY AND GOVERNANCE CONTROLS:
1. Strict Provenance and Integrity Verification:
   Only documents that are downloaded, verified against official records, have
   an explicit verification basis, and match their expected SHA-256 checksums
   are eligible for production indexing promotion (is_indexed=True).
2. Synthetic and Unverified Exclusion:
   Synthetic demonstration documents or unverified candidate documents are
   strictly rejected from production indexing.
3. Unreliable Table Exclusion (Safety Requirement 5):
   Table-heavy PHC pages 51, 94, and 95 contain complex multi-column human
   resources for health (HRH) performance benchmarks and staffing tables:
   - Page 51: "Minimum Performance Standards for human resource for health"
   - Pages 94 & 95: Annexure 5 "Roles & Responsibilities of staff at PHC/UPHC"
   Flat text extraction collapses multi-column alignment across Essential vs
   Desirable designations and facility tiers. Chunks originating from these
   three pages are strictly excluded from production indexing until structured
   table extraction is corrected.
4. Offline and Deterministic Operation:
   Production indexing executes completely offline without external network
   access, API keys, or non-deterministic side effects.
5. Exact Provenance Preservation:
   Document IDs, authoritative source URLs, 1-based page numbers, facility tier
   metadata, and text contents are preserved without alteration during indexing.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

from app.ingestion.manifest_loader import ChecksumStatus, ManifestLoader
from app.retrieval.bm25_retriever import BM25Retriever
from app.schemas.documents import DocumentChunk, DocumentMetadata, DocumentRegistry

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.schemas.context import SufficiencyPolicy
    from app.synthesis.llm_provider import LLMProvider
    from app.synthesis.service import HealthcareNavigationService

logger = logging.getLogger(__name__)

# Table-heavy PHC pages excluded due to unreliable flat-text table extraction
EXCLUDED_UNRELIABLE_PHC_PAGES: tuple[int, ...] = (51, 94, 95)

# Architectural CAD blueprints, multi-column staffing, and clinical drug lists excluded from CHC
EXCLUDED_UNRELIABLE_CHC_PAGES: tuple[int, ...] = (
    *range(100, 113),
    116,
    117,
    118,
    *range(127, 149),
    *range(170, 177),
)

# Architectural CAD blueprints, multi-column staffing, and clinical drug lists excluded from SDH-DH
EXCLUDED_UNRELIABLE_SDH_DH_PAGES: tuple[int, ...] = (
    *range(106, 144),
    *range(151, 159),
    *range(176, 202),
    *range(234, 243),
)

# Internal SHA staffing rosters and internal anti-fraud audit algorithms excluded from PM-JAY
EXCLUDED_UNRELIABLE_PMJAY_PAGES: tuple[int, ...] = (
    *range(13, 17),
    *range(81, 97),
)

# Authoritative IPHS documents registered for production indexing
OFFICIAL_IPHS_DOCUMENT_IDS: tuple[str, ...] = (
    "iphs_2022_shc_hwc_uhwc",
    "iphs_2022_phc_uphc",
    "iphs_2022_chc_uchc",
    "iphs_2022_sdh_dh",
)

# Authoritative Government Scheme documents registered for production indexing
OFFICIAL_SCHEME_DOCUMENT_IDS: tuple[str, ...] = (
    "pmjay_operational_guidelines",
    "pmjay_pmam_guidelines",
    "mjpjay_integrated_guidelines",
    "mjpjay_gr_2025",
)

# Complete set of official production documents
OFFICIAL_PRODUCTION_DOCUMENT_IDS: tuple[str, ...] = (
    *OFFICIAL_IPHS_DOCUMENT_IDS,
    *OFFICIAL_SCHEME_DOCUMENT_IDS,
)


class ProductionIndexingError(Exception):
    """Raised when production document indexing or integrity verification fails."""


def load_production_registry(
    data_dir: Path | str | None = None,
    manifest_loader: ManifestLoader | None = None,
) -> DocumentRegistry:
    """Load and promote verified official documents to a production DocumentRegistry.

    Inspects each official registered document, verifies local file existence and
    SHA-256 checksum, ensures it is not synthetic demo data, and promotes its
    metadata to `is_indexed=True`.

    Args:
        data_dir: Optional base path to data directory.
        manifest_loader: Optional pre-configured ManifestLoader.

    Returns:
        DocumentRegistry containing promoted, production-indexed documents.

    Raises:
        ProductionIndexingError: If a required official document is missing,
            unverified, synthetic, or fails checksum verification.
    """
    loader = manifest_loader if manifest_loader is not None else ManifestLoader(data_dir=data_dir)
    raw_registry = loader.load_manifest()

    promoted_docs: list[DocumentMetadata] = []

    for doc_id in OFFICIAL_PRODUCTION_DOCUMENT_IDS:
        doc = raw_registry.get_document(doc_id)
        if doc is None:
            raise ProductionIndexingError(
                f"Required official document '{doc_id}' is not registered in manifest."
            )

        if doc.is_synthetic_demo:
            raise ProductionIndexingError(
                f"Document '{doc_id}' is marked as synthetic demo data and cannot be indexed for production."
            )

        if not doc.is_verified or not doc.verification_basis:
            raise ProductionIndexingError(
                f"Document '{doc_id}' lacks verified status or verification basis."
            )

        if not doc.is_downloaded:
            raise ProductionIndexingError(
                f"Document '{doc_id}' is not downloaded on local filesystem."
            )

        # Confirm physical file presence and SHA-256 match
        inspection = loader.inspect_local_file(doc)
        if not inspection.file_exists:
            raise ProductionIndexingError(
                f"Local PDF file missing for document '{doc_id}' at: {inspection.resolved_path}"
            )
        if inspection.checksum_status != ChecksumStatus.MATCH:
            raise ProductionIndexingError(
                f"Checksum mismatch for document '{doc_id}': status={inspection.checksum_status}, "
                f"expected={doc.expected_sha256}, calculated={inspection.calculated_sha256}."
            )

        # Promote document to indexed state for production
        promoted_doc = doc.model_copy(update={"is_indexed": True})
        promoted_docs.append(promoted_doc)

    production_registry = DocumentRegistry(
        manifest_version=raw_registry.manifest_version,
        last_updated=raw_registry.last_updated,
        documents=promoted_docs,
    )
    logger.info(
        "Production document registry successfully loaded: %d verified documents promoted to indexed.",
        len(promoted_docs),
    )
    return production_registry


def load_production_chunks(
    data_dir: Path | str | None = None,
    excluded_phc_pages: Sequence[int] = EXCLUDED_UNRELIABLE_PHC_PAGES,
    excluded_chc_pages: Sequence[int] = EXCLUDED_UNRELIABLE_CHC_PAGES,
    excluded_sdh_dh_pages: Sequence[int] = EXCLUDED_UNRELIABLE_SDH_DH_PAGES,
    excluded_pmjay_pages: Sequence[int] = EXCLUDED_UNRELIABLE_PMJAY_PAGES,
) -> list[DocumentChunk]:
    """Load, validate, and promote official IPHS and Scheme chunks to production indexing.

    Loads chunks from:
    1. IPHS 2022 Volume-IV (SHC-HWC / UHWC): all verified chunks.
    2. IPHS 2022 Volume-III (PHC / UPHC): verified chunks excluding unreliable
       table pages (pages 51, 94, and 95 by default).
    3. IPHS 2022 Volume-II (CHC / UCHC): verified chunks excluding architectural
       blueprints, multi-column staffing, and clinical drug lists.
    4. IPHS 2022 Volume-I (SDH & DH): verified chunks excluding architectural
       blueprints, multi-column staffing, and clinical drug lists.
    5. PM-JAY Operational Guidelines: verified chunks excluding internal SHA
       staffing rosters (pp. 13-16) and anti-fraud audit algorithms (pp. 81-96).
    6. PM-JAY PMAM Guidelines: all verified patient navigation chunks.
    7. Maharashtra MJPJAY Integrated Guidelines: all verified universal coverage chunks.
    8. Maharashtra MJPJAY GR 2025: all verified administrative implementation chunks.

    Promotes all eligible chunks to `is_indexed=True` while preserving complete
    provenance, page numbers, and chunk IDs.

    Args:
        data_dir: Optional base path to data directory.
        excluded_phc_pages: Page numbers from PHC guidelines to exclude.
        excluded_chc_pages: Page numbers from CHC guidelines to exclude.
        excluded_sdh_dh_pages: Page numbers from SDH-DH guidelines to exclude.
        excluded_pmjay_pages: Page numbers from PM-JAY guidelines to exclude.

    Returns:
        List of validated, promoted DocumentChunk objects.

    Raises:
        ProductionIndexingError: If artifact files are missing or contain corrupt records.
    """
    resolved_data_dir = (
        Path(data_dir).resolve()
        if data_dir is not None
        else (Path(__file__).resolve().parent.parent.parent / "data").resolve()
    )
    processed_dir = resolved_data_dir / "processed"

    from app.ingestion.ingestion_pipeline import deserialize_chunks_from_jsonl

    # 1. Load Volume-IV chunks (SHC-HWC & UHWC)
    v4_path = processed_dir / "iphs_2022_shc_hwc_uhwc_chunks.jsonl"
    if not v4_path.is_file():
        raise ProductionIndexingError(f"Volume-IV chunks file not found at: {v4_path}")

    v4_raw_chunks = deserialize_chunks_from_jsonl(v4_path)
    promoted_v4_chunks: list[DocumentChunk] = []
    for c in v4_raw_chunks:
        if c.document_id != "iphs_2022_shc_hwc_uhwc":
            raise ProductionIndexingError(
                f"Unexpected document_id '{c.document_id}' in Volume-IV chunks file."
            )
        if not c.is_official_document or not c.is_verified:
            raise ProductionIndexingError(
                f"Chunk '{c.chunk_id}' violates official/verified trust invariants."
            )
        promoted = c.model_copy(update={"is_indexed": True})
        promoted_v4_chunks.append(promoted)

    # 2. Load Volume-III chunks (PHC & UPHC), filtering unreliable table pages
    v3_path = processed_dir / "iphs_2022_phc_uphc_chunks.jsonl"
    if not v3_path.is_file():
        raise ProductionIndexingError(f"Volume-III chunks file not found at: {v3_path}")

    v3_raw_chunks = deserialize_chunks_from_jsonl(v3_path)
    promoted_v3_chunks: list[DocumentChunk] = []
    excluded_phc_set = set(excluded_phc_pages)
    excluded_phc_count = 0

    for c in v3_raw_chunks:
        if c.document_id != "iphs_2022_phc_uphc":
            raise ProductionIndexingError(
                f"Unexpected document_id '{c.document_id}' in Volume-III chunks file."
            )
        if not c.is_official_document or not c.is_verified:
            raise ProductionIndexingError(
                f"Chunk '{c.chunk_id}' violates official/verified trust invariants."
            )
        if c.page_number in excluded_phc_set:
            excluded_phc_count += 1
            continue
        promoted = c.model_copy(update={"is_indexed": True})
        promoted_v3_chunks.append(promoted)

    # 3. Load Volume-II chunks (CHC & UCHC), filtering blueprints, staffing, and clinical lists
    v2_path = processed_dir / "iphs_2022_chc_uchc_chunks.jsonl"
    if not v2_path.is_file():
        raise ProductionIndexingError(f"Volume-II chunks file not found at: {v2_path}")

    v2_raw_chunks = deserialize_chunks_from_jsonl(v2_path)
    promoted_v2_chunks: list[DocumentChunk] = []
    excluded_chc_set = set(excluded_chc_pages)
    excluded_chc_count = 0

    for c in v2_raw_chunks:
        if c.document_id != "iphs_2022_chc_uchc":
            raise ProductionIndexingError(
                f"Unexpected document_id '{c.document_id}' in Volume-II chunks file."
            )
        if not c.is_official_document or not c.is_verified:
            raise ProductionIndexingError(
                f"Chunk '{c.chunk_id}' violates official/verified trust invariants."
            )
        if c.page_number in excluded_chc_set:
            excluded_chc_count += 1
            continue
        promoted = c.model_copy(update={"is_indexed": True})
        promoted_v2_chunks.append(promoted)

    # 4. Load Volume-I chunks (SDH & DH), filtering blueprints, staffing, and clinical lists
    v1_path = processed_dir / "iphs_2022_sdh_dh_chunks.jsonl"
    if not v1_path.is_file():
        raise ProductionIndexingError(f"Volume-I chunks file not found at: {v1_path}")

    v1_raw_chunks = deserialize_chunks_from_jsonl(v1_path)
    promoted_v1_chunks: list[DocumentChunk] = []
    excluded_sdh_set = set(excluded_sdh_dh_pages)
    excluded_sdh_count = 0

    for c in v1_raw_chunks:
        if c.document_id != "iphs_2022_sdh_dh":
            raise ProductionIndexingError(
                f"Unexpected document_id '{c.document_id}' in Volume-I chunks file."
            )
        if not c.is_official_document or not c.is_verified:
            raise ProductionIndexingError(
                f"Chunk '{c.chunk_id}' violates official/verified trust invariants."
            )
        if c.page_number in excluded_sdh_set:
            excluded_sdh_count += 1
            continue
        promoted = c.model_copy(update={"is_indexed": True})
        promoted_v1_chunks.append(promoted)

    # 5. Load PM-JAY Operational Guidelines chunks, filtering internal staffing and anti-fraud pages
    pmjay_path = processed_dir / "pmjay_operational_guidelines_chunks.jsonl"
    if not pmjay_path.is_file():
        raise ProductionIndexingError(
            f"PM-JAY Operational Guidelines chunks file not found at: {pmjay_path}"
        )

    pmjay_raw_chunks = deserialize_chunks_from_jsonl(pmjay_path)
    promoted_pmjay_chunks: list[DocumentChunk] = []
    excluded_pmjay_set = set(excluded_pmjay_pages)
    excluded_pmjay_count = 0

    for c in pmjay_raw_chunks:
        if c.document_id != "pmjay_operational_guidelines":
            raise ProductionIndexingError(
                f"Unexpected document_id '{c.document_id}' in PM-JAY Operational Guidelines chunks file."
            )
        if not c.is_official_document or not c.is_verified:
            raise ProductionIndexingError(
                f"Chunk '{c.chunk_id}' violates official/verified trust invariants."
            )
        if c.page_number in excluded_pmjay_set:
            excluded_pmjay_count += 1
            continue
        promoted = c.model_copy(update={"is_indexed": True})
        promoted_pmjay_chunks.append(promoted)

    # 6. Load PM-JAY PMAM Guidelines chunks
    pmam_path = processed_dir / "pmjay_pmam_guidelines_chunks.jsonl"
    if not pmam_path.is_file():
        raise ProductionIndexingError(f"PMAM Guidelines chunks file not found at: {pmam_path}")

    pmam_raw_chunks = deserialize_chunks_from_jsonl(pmam_path)
    promoted_pmam_chunks: list[DocumentChunk] = []
    for c in pmam_raw_chunks:
        if c.document_id != "pmjay_pmam_guidelines":
            raise ProductionIndexingError(
                f"Unexpected document_id '{c.document_id}' in PMAM Guidelines chunks file."
            )
        if not c.is_official_document or not c.is_verified:
            raise ProductionIndexingError(
                f"Chunk '{c.chunk_id}' violates official/verified trust invariants."
            )
        promoted = c.model_copy(update={"is_indexed": True})
        promoted_pmam_chunks.append(promoted)

    # 7. Load Maharashtra MJPJAY Integrated Guidelines chunks
    mjpjay_path = processed_dir / "mjpjay_integrated_guidelines_chunks.jsonl"
    if not mjpjay_path.is_file():
        raise ProductionIndexingError(
            f"MJPJAY Integrated Guidelines chunks file not found at: {mjpjay_path}"
        )

    mjpjay_raw_chunks = deserialize_chunks_from_jsonl(mjpjay_path)
    promoted_mjpjay_chunks: list[DocumentChunk] = []
    for c in mjpjay_raw_chunks:
        if c.document_id != "mjpjay_integrated_guidelines":
            raise ProductionIndexingError(
                f"Unexpected document_id '{c.document_id}' in MJPJAY Integrated Guidelines chunks file."
            )
        if not c.is_official_document or not c.is_verified:
            raise ProductionIndexingError(
                f"Chunk '{c.chunk_id}' violates official/verified trust invariants."
            )
        promoted = c.model_copy(update={"is_indexed": True})
        promoted_mjpjay_chunks.append(promoted)

    # 8. Load Maharashtra MJPJAY GR 2025 chunks
    gr_path = processed_dir / "mjpjay_gr_2025_chunks.jsonl"
    if not gr_path.is_file():
        raise ProductionIndexingError(f"MJPJAY GR 2025 chunks file not found at: {gr_path}")

    gr_raw_chunks = deserialize_chunks_from_jsonl(gr_path)
    promoted_gr_chunks: list[DocumentChunk] = []
    for c in gr_raw_chunks:
        if c.document_id != "mjpjay_gr_2025":
            raise ProductionIndexingError(
                f"Unexpected document_id '{c.document_id}' in MJPJAY GR 2025 chunks file."
            )
        if not c.is_official_document or not c.is_verified:
            raise ProductionIndexingError(
                f"Chunk '{c.chunk_id}' violates official/verified trust invariants."
            )
        promoted = c.model_copy(update={"is_indexed": True})
        promoted_gr_chunks.append(promoted)

    all_chunks = (
        promoted_v4_chunks
        + promoted_v3_chunks
        + promoted_v2_chunks
        + promoted_v1_chunks
        + promoted_pmjay_chunks
        + promoted_pmam_chunks
        + promoted_mjpjay_chunks
        + promoted_gr_chunks
    )
    logger.info(
        "Production chunks loaded: %d total (%d SHC-HWC, %d PHC, %d CHC, %d SDH-DH, "
        "%d PM-JAY, %d PMAM, %d MJPJAY, %d MJPJAY-GR; "
        "excluded: %d PHC, %d CHC, %d SDH-DH, %d PM-JAY).",
        len(all_chunks),
        len(promoted_v4_chunks),
        len(promoted_v3_chunks),
        len(promoted_v2_chunks),
        len(promoted_v1_chunks),
        len(promoted_pmjay_chunks),
        len(promoted_pmam_chunks),
        len(promoted_mjpjay_chunks),
        len(promoted_gr_chunks),
        excluded_phc_count,
        excluded_chc_count,
        excluded_sdh_count,
        excluded_pmjay_count,
    )
    return all_chunks


def build_production_bm25_retriever(
    data_dir: Path | str | None = None,
    document_registry: DocumentRegistry | None = None,
    chunks: Sequence[DocumentChunk] | None = None,
    excluded_phc_pages: Sequence[int] = EXCLUDED_UNRELIABLE_PHC_PAGES,
    excluded_chc_pages: Sequence[int] = EXCLUDED_UNRELIABLE_CHC_PAGES,
    excluded_sdh_dh_pages: Sequence[int] = EXCLUDED_UNRELIABLE_SDH_DH_PAGES,
    excluded_pmjay_pages: Sequence[int] = EXCLUDED_UNRELIABLE_PMJAY_PAGES,
) -> BM25Retriever:
    """Build a production-grade BM25 keyword retriever indexing official IPHS chunks.

    Args:
        data_dir: Optional base path to data directory.
        document_registry: Optional pre-loaded production DocumentRegistry.
        chunks: Optional pre-loaded production chunks.
        excluded_phc_pages: PHC page numbers excluded from indexing.
        excluded_chc_pages: CHC page numbers excluded from indexing.
        excluded_sdh_dh_pages: SDH-DH page numbers excluded from indexing.
        excluded_pmjay_pages: PM-JAY page numbers excluded from indexing.

    Returns:
        Configured BM25Retriever indexing all production chunks.

    Raises:
        ProductionIndexingError: If chunk indexing count does not match loaded chunks.
    """
    registry = (
        document_registry
        if document_registry is not None
        else load_production_registry(data_dir=data_dir)
    )
    production_chunks = (
        list(chunks)
        if chunks is not None
        else load_production_chunks(
            data_dir=data_dir,
            excluded_phc_pages=excluded_phc_pages,
            excluded_chc_pages=excluded_chc_pages,
            excluded_sdh_dh_pages=excluded_sdh_dh_pages,
            excluded_pmjay_pages=excluded_pmjay_pages,
        )
    )

    retriever = BM25Retriever(
        chunks=production_chunks,
        document_registry=registry,
        allow_unverified_dev_chunks=False,
        offline_evaluation_mode=False,
    )

    if retriever.indexed_chunk_count != len(production_chunks):
        raise ProductionIndexingError(
            f"Production BM25Retriever indexed {retriever.indexed_chunk_count} chunks, "
            f"expected {len(production_chunks)}."
        )

    return retriever


def create_production_navigation_service(
    data_dir: Path | str | None = None,
    provider: LLMProvider | None = None,
    retriever: Any | None = None,
    excluded_phc_pages: Sequence[int] = EXCLUDED_UNRELIABLE_PHC_PAGES,
    excluded_chc_pages: Sequence[int] = EXCLUDED_UNRELIABLE_CHC_PAGES,
    excluded_sdh_dh_pages: Sequence[int] = EXCLUDED_UNRELIABLE_SDH_DH_PAGES,
    excluded_pmjay_pages: Sequence[int] = EXCLUDED_UNRELIABLE_PMJAY_PAGES,
    sufficiency_policy: SufficiencyPolicy | None = None,
    use_hybrid: bool = False,
    embedding_model: Any | None = None,
) -> HealthcareNavigationService:
    """Construct a HealthcareNavigationService wired to production-indexed IPHS guidelines.

    Wires:
    1. Production DocumentRegistry containing official IPHS and Scheme documents.
    2. Production BM25Retriever or HybridRetriever indexing authentic chunks.
    3. GroundedContextBuilder enforcing zero-trust boundaries and evidence sufficiency.
    4. ImprovedPromptStrategy formatting injection-isolated prompts.
    5. Pluggable LLMProvider (dynamic GeminiProvider when GEMINI_API_KEY is present,
       defaulting to deterministic MockLLMProvider).

    Args:
        data_dir: Optional base data directory path.
        provider: Optional LLMProvider. If omitted, checks GEMINI_API_KEY or defaults to mock.
        retriever: Optional explicit retriever instance.
        excluded_phc_pages: PHC pages excluded due to unreliable table formatting.
        excluded_chc_pages: CHC pages excluded due to blueprints/clinical lists.
        excluded_sdh_dh_pages: SDH-DH pages excluded due to blueprints/clinical lists.
        excluded_pmjay_pages: PM-JAY pages excluded due to internal staffing/fraud algorithms.
        sufficiency_policy: Optional custom evidence sufficiency policy.
        use_hybrid: Whether to enable HybridRetriever (combining BM25 and Semantic).
        embedding_model: Optional custom EmbeddingModel for HybridRetriever.

    Returns:
        Fully configured, production-indexed HealthcareNavigationService.
    """
    import os

    from app.synthesis.context_builder import GroundedContextBuilder
    from app.synthesis.prompts import ImprovedPromptStrategy
    from app.synthesis.service import HealthcareNavigationService

    registry = load_production_registry(data_dir=data_dir)
    chunks = load_production_chunks(
        data_dir=data_dir,
        excluded_phc_pages=excluded_phc_pages,
        excluded_chc_pages=excluded_chc_pages,
        excluded_sdh_dh_pages=excluded_sdh_dh_pages,
        excluded_pmjay_pages=excluded_pmjay_pages,
    )

    if retriever is not None:
        active_retriever = retriever
    elif use_hybrid or os.environ.get("AROGYA_USE_HYBRID", "").strip().lower() in ("true", "1"):
        from app.retrieval.hybrid_retriever import HybridRetriever
        from app.retrieval.semantic_retriever import SemanticRetriever

        bm25 = build_production_bm25_retriever(
            document_registry=registry,
            chunks=chunks,
        )
        if embedding_model is not None:
            semantic = SemanticRetriever(
                embedding_model=embedding_model,
                chunks=chunks,
                document_registry=registry,
            )
            active_retriever = HybridRetriever(
                bm25_retriever=bm25,
                semantic_retriever=semantic,
                allow_partial_results=True,
            )
        else:
            api_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if api_key:
                try:
                    from app.retrieval.embedding_model import GeminiEmbeddingModel

                    gemini_emb = GeminiEmbeddingModel()
                    semantic = SemanticRetriever(
                        embedding_model=gemini_emb,
                        chunks=chunks,
                        document_registry=registry,
                    )
                    active_retriever = HybridRetriever(
                        bm25_retriever=bm25,
                        semantic_retriever=semantic,
                        allow_partial_results=True,
                    )
                except Exception as exc:
                    logger.warning("Failed to initialize semantic retriever for hybrid: %s", exc)
                    active_retriever = bm25
            else:
                active_retriever = bm25
    else:
        active_retriever = build_production_bm25_retriever(
            document_registry=registry,
            chunks=chunks,
        )

    if provider is not None:
        llm_provider = provider
    elif "pytest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
        from app.synthesis.llm_provider import MockLLMProvider

        llm_provider = MockLLMProvider(provider_name="mock", synthesize_offline=True)
    else:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            # Safely check for .env in project root or current working directory
            for env_dir in [Path.cwd(), Path(__file__).resolve().parent.parent.parent.parent]:
                env_file = env_dir / ".env"
                if env_file.is_file():
                    try:
                        with open(env_file, encoding="utf-8") as f:
                            for line in f:
                                line = line.strip()
                                if line and not line.startswith("#") and "=" in line:
                                    k, v = line.split("=", 1)
                                    k = k.strip()
                                    v = v.strip().strip("'\"")
                                    if k not in os.environ:
                                        os.environ[k] = v
                        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
                    except Exception as env_exc:
                        logger.debug("Failed reading .env file: %s", env_exc)
                    if api_key:
                        break

        if api_key:
            try:
                from app.synthesis.providers.gemini import GeminiProvider

                target_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
                llm_provider = GeminiProvider(default_model=target_model)
            except Exception as exc:
                logger.warning("Failed to initialize GeminiProvider from GEMINI_API_KEY: %s", exc)
                from app.synthesis.llm_provider import MockLLMProvider

                llm_provider = MockLLMProvider(provider_name="mock", synthesize_offline=True)
        else:
            from app.synthesis.llm_provider import MockLLMProvider

            llm_provider = MockLLMProvider(provider_name="mock", synthesize_offline=True)

    return HealthcareNavigationService(
        retriever=active_retriever,
        document_registry=registry,
        context_builder=GroundedContextBuilder(policy=sufficiency_policy),
        prompt_strategy=ImprovedPromptStrategy(),
        provider=llm_provider,
        sufficiency_policy=sufficiency_policy,
    )
