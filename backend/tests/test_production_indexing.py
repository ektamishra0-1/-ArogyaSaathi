"""Unit and integration tests for ArogyaSaathi Production Document Indexing.

Verifies:
1. Production registry promotion of authentic IPHS Volume-IV and Volume-III.
2. Provenance preservation: document IDs, page numbers, facility-tier scope, URLs, titles.
3. Strict rejection of synthetic demo documents or unverified records.
4. Checksum verification before promotion to production index.
5. Exclusion of unreliable table-heavy PHC pages 51, 94, and 95.
6. Production chunk counts (497 SHC-HWC + 497 PHC = 994 total).
7. Production BM25Retriever indexing count equals loaded chunk count.
8. Grounded retrieval across both Volume-IV and Volume-III documents.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

if TYPE_CHECKING:
    from pathlib import Path

import pytest

from app.ingestion.manifest_loader import ChecksumStatus, ManifestLoader
from app.retrieval.production_index import (
    EXCLUDED_UNRELIABLE_PHC_PAGES,
    EXCLUDED_UNRELIABLE_PMJAY_PAGES,
    OFFICIAL_PRODUCTION_DOCUMENT_IDS,
    ProductionIndexingError,
    build_production_bm25_retriever,
    create_production_navigation_service,
    load_production_chunks,
    load_production_registry,
)
from app.schemas.documents import (
    DocumentMetadata,
    DocumentRegistry,
    FacilityTier,
)
from app.schemas.requests import HealthcareQueryRequest, SupportedLanguage
from app.schemas.responses import ResponseCategory


class TestProductionRegistryPromotion:
    """Tests for load_production_registry."""

    def test_production_registry_promotes_both_iphs_documents(self) -> None:
        """All eight official documents (4 IPHS + 4 Schemes) are verified and promoted to is_indexed=True."""
        registry = load_production_registry()

        assert len(registry.documents) == 8
        doc_ids = {doc.document_id for doc in registry.documents}
        assert doc_ids == set(OFFICIAL_PRODUCTION_DOCUMENT_IDS)

        for doc in registry.documents:
            assert doc.is_indexed is True
            assert doc.is_verified is True
            assert doc.is_downloaded is True
            assert doc.is_synthetic_demo is False
            assert doc.verification_basis is not None
            assert len(doc.verification_basis) > 0
            assert doc.expected_sha256 is not None
            assert len(doc.expected_sha256) == 64

        # Specific facility tier scope checks
        v4 = registry.get_document("iphs_2022_shc_hwc_uhwc")
        assert v4 is not None
        assert set(v4.facility_tier_scope) == {FacilityTier.SHC_HWC, FacilityTier.UHWC}

        v3 = registry.get_document("iphs_2022_phc_uphc")
        assert v3 is not None
        assert v3.facility_tier_scope == [FacilityTier.PHC]

        v2 = registry.get_document("iphs_2022_chc_uchc")
        assert v2 is not None
        assert v2.facility_tier_scope == [FacilityTier.CHC]

        v1 = registry.get_document("iphs_2022_sdh_dh")
        assert v1 is not None
        assert set(v1.facility_tier_scope) == {FacilityTier.SDH, FacilityTier.DH}

        # Scheme document checks
        pmjay = registry.get_document("pmjay_operational_guidelines")
        assert pmjay is not None
        assert pmjay.healthcare_domain == "GOVERNMENT_SCHEMES"

        mjpjay = registry.get_document("mjpjay_integrated_guidelines")
        assert mjpjay is not None
        assert mjpjay.geographic_scope == "MAHARASHTRA"

    def test_production_registry_rejects_missing_document(self) -> None:
        """Manifest missing an official document raises ProductionIndexingError."""
        mock_loader = MagicMock(spec=ManifestLoader)
        empty_registry = DocumentRegistry(documents=[])
        mock_loader.load_manifest.return_value = empty_registry

        with pytest.raises(ProductionIndexingError, match="is not registered in manifest"):
            load_production_registry(manifest_loader=mock_loader)

    def test_production_registry_rejects_synthetic_document(self) -> None:
        """Synthetic demo documents are strictly forbidden from production indexing."""
        mock_loader = MagicMock(spec=ManifestLoader)
        synthetic_doc = DocumentMetadata(
            document_id="iphs_2022_shc_hwc_uhwc",
            title="Synthetic IPHS Demo",
            authoritative_source_url="https://example.gov.in/demo.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            is_downloaded=True,
            is_verified=False,
            is_synthetic_demo=True,
            synthetic_demo_label="SYNTHETIC DEMO DATA, NOT REAL POLICY",
        )
        mock_loader.load_manifest.return_value = DocumentRegistry(documents=[synthetic_doc])

        with pytest.raises(ProductionIndexingError, match="marked as synthetic demo data"):
            load_production_registry(manifest_loader=mock_loader)

    def test_production_registry_rejects_checksum_mismatch(self) -> None:
        """Corrupt local file with mismatched checksum is rejected."""
        mock_loader = MagicMock(spec=ManifestLoader)
        real_doc = DocumentMetadata(
            document_id="iphs_2022_shc_hwc_uhwc",
            title="Real Title",
            authoritative_source_url="https://example.gov.in/real.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="iphs.pdf",
            expected_sha256="8305677d7a095e8fb270d77d6f09bbd1dfe6b2b1606383ac7a6b0821da86dc54",
            is_downloaded=True,
            is_verified=True,
            verification_basis="Official Gazette Notice",
        )
        mock_loader.load_manifest.return_value = DocumentRegistry(documents=[real_doc])
        inspection = MagicMock()
        inspection.file_exists = True
        inspection.checksum_status = ChecksumStatus.MISMATCH
        inspection.calculated_sha256 = (
            "0000000000000000000000000000000000000000000000000000000000000000"
        )
        mock_loader.inspect_local_file.return_value = inspection

        with pytest.raises(ProductionIndexingError, match="Checksum mismatch"):
            load_production_registry(manifest_loader=mock_loader)


class TestProductionChunksLoadingAndTableExclusion:
    """Tests for load_production_chunks and table page exclusions."""

    def test_production_chunks_exact_counts_and_exclusion(self) -> None:
        """Loads verified chunks from all 4 IPHS volumes and 4 Scheme documents with precise exclusions."""
        chunks = load_production_chunks()

        # 497 (SHC-HWC) + 497 (PHC) + 618 (CHC) + 826 (SDH-DH) + 354 (PM-JAY) + 36 (PMAM) + 26 (MJPJAY) + 15 (GR) = 2,869
        assert len(chunks) == 2869

        v4_chunks = [c for c in chunks if c.document_id == "iphs_2022_shc_hwc_uhwc"]
        v3_chunks = [c for c in chunks if c.document_id == "iphs_2022_phc_uphc"]
        v2_chunks = [c for c in chunks if c.document_id == "iphs_2022_chc_uchc"]
        v1_chunks = [c for c in chunks if c.document_id == "iphs_2022_sdh_dh"]
        pmjay_chunks = [c for c in chunks if c.document_id == "pmjay_operational_guidelines"]
        pmam_chunks = [c for c in chunks if c.document_id == "pmjay_pmam_guidelines"]
        mjpjay_chunks = [c for c in chunks if c.document_id == "mjpjay_integrated_guidelines"]
        gr_chunks = [c for c in chunks if c.document_id == "mjpjay_gr_2025"]

        assert len(v4_chunks) == 497
        assert len(v3_chunks) == 497
        assert len(v2_chunks) == 618
        assert len(v1_chunks) == 826
        assert len(pmjay_chunks) == 354
        assert len(pmam_chunks) == 36
        assert len(mjpjay_chunks) == 26
        assert len(gr_chunks) == 15

        # Verify all chunks are promoted to is_indexed=True
        for c in chunks:
            assert c.is_indexed is True
            assert c.is_verified is True
            assert c.is_official_document is True
            assert len(c.text) > 0
            assert c.page_number >= 1

        # Verify pages 51, 94, and 95 are strictly absent from PHC chunks
        phc_pages = {c.page_number for c in v3_chunks}
        for excluded_page in EXCLUDED_UNRELIABLE_PHC_PAGES:
            assert excluded_page not in phc_pages, (
                f"Page {excluded_page} found in production PHC chunks despite exclusion requirement!"
            )

        # Verify PM-JAY excluded pages are strictly absent
        pmjay_pages = {c.page_number for c in pmjay_chunks}
        for excluded_page in EXCLUDED_UNRELIABLE_PMJAY_PAGES:
            assert excluded_page not in pmjay_pages, (
                f"Page {excluded_page} found in production PM-JAY chunks despite exclusion requirement!"
            )

    def test_load_production_chunks_missing_artifact_raises(self, tmp_path: Path) -> None:
        """Missing chunks artifact directory raises ProductionIndexingError."""
        with pytest.raises(ProductionIndexingError, match="chunks file not found"):
            load_production_chunks(data_dir=tmp_path)


class TestProductionBM25Retriever:
    """Tests for build_production_bm25_retriever."""

    def test_production_bm25_retriever_initialization(self) -> None:
        """BM25Retriever indexes all 2869 production chunks without dropping any."""
        retriever = build_production_bm25_retriever()
        assert retriever.indexed_chunk_count == 2869
        assert retriever.vocabulary_size > 5000
        assert retriever.allow_unverified_dev_chunks is False
        assert retriever.offline_evaluation_mode is False

    def test_production_bm25_retrieves_both_documents(self) -> None:
        """Retriever returns relevant chunks across all four IPHS and scheme documents."""
        retriever = build_production_bm25_retriever()

        # SHC query
        shc_results = retriever.search(
            "What maternal and child health routine immunization services are available at Sub-Health Centres?",
            top_k=3,
        )
        assert len(shc_results) >= 1
        assert shc_results[0].chunk.document_id == "iphs_2022_shc_hwc_uhwc"
        assert shc_results[0].chunk.is_indexed is True

        # PHC query
        phc_results = retriever.search(
            "What are the population coverage norms for a Primary Health Centre in hilly and tribal areas?",
            top_k=3,
        )
        assert len(phc_results) >= 1
        assert phc_results[0].chunk.document_id == "iphs_2022_phc_uphc"
        assert phc_results[0].chunk.is_indexed is True

        # CHC query
        chc_results = retriever.search(
            "What are the population norms and bed capacity for a Community Health Centre?",
            top_k=3,
        )
        assert len(chc_results) >= 1
        assert chc_results[0].chunk.document_id == "iphs_2022_chc_uchc"
        assert chc_results[0].chunk.is_indexed is True

        # SDH-DH query
        sdh_results = retriever.search(
            "What are the hospital bed allocation targets per population for District Hospitals?",
            top_k=3,
        )
        assert len(sdh_results) >= 1
        assert sdh_results[0].chunk.document_id == "iphs_2022_sdh_dh"
        assert sdh_results[0].chunk.is_indexed is True

        # PM-JAY query
        pmjay_results = retriever.search(
            "What are the rural deprivation criteria D1 to D5 under Ayushman Bharat PM-JAY?",
            top_k=3,
        )
        assert len(pmjay_results) >= 1
        assert pmjay_results[0].chunk.document_id == "pmjay_operational_guidelines"
        assert pmjay_results[0].chunk.is_indexed is True

        # PMAM query
        pmam_results = retriever.search(
            "What are the responsibilities of a Pradhan Mantri Arogya Mitra at an empanelled hospital helpdesk?",
            top_k=3,
        )
        assert len(pmam_results) >= 1
        assert pmam_results[0].chunk.document_id == "pmjay_pmam_guidelines"
        assert pmam_results[0].chunk.is_indexed is True

        # MJPJAY query
        mjpjay_results = retriever.search(
            "What is the health insurance coverage under Maharashtra MJPJAY for White Ration Card holders?",
            top_k=3,
        )
        assert len(mjpjay_results) >= 1
        assert mjpjay_results[0].chunk.document_id == "mjpjay_integrated_guidelines"
        assert mjpjay_results[0].chunk.is_indexed is True


class TestProductionServiceEndToEnd:
    """Tests for create_production_navigation_service and HealthcareNavigationService."""

    def test_production_service_wiring_and_answerable_query(self) -> None:
        """HealthcareNavigationService navigates answerable query with citations."""
        service = create_production_navigation_service()

        assert service.document_registry is not None
        assert len(service.document_registry.documents) == 8
        assert service.retriever.indexed_chunk_count == 2869

        req = HealthcareQueryRequest(
            message="What immunization services are available at Sub-Health Centres?",
            language=SupportedLanguage.EN,
        )
        resp = service.navigate(req)

        assert resp.category == ResponseCategory.NORMAL
        assert resp.is_grounded is True
        assert resp.is_emergency is False
        assert len(resp.citations) >= 1

        citation = resp.citations[0]
        assert citation.document_id == "iphs_2022_shc_hwc_uhwc"
        assert citation.is_official_document is True
        assert citation.is_verified is True
        assert citation.verification_source is not None

    def test_production_service_navigates_pmjay_scheme_query(self) -> None:
        """HealthcareNavigationService navigates PM-JAY scheme query with citations."""
        service = create_production_navigation_service()
        req = HealthcareQueryRequest(
            message="What are the deprivation criteria D1 to D5 for rural households under Ayushman Bharat PM-JAY?",
            language=SupportedLanguage.EN,
        )
        resp = service.navigate(req)

        assert resp.category == ResponseCategory.NORMAL
        assert resp.is_grounded is True
        assert resp.is_emergency is False
        assert len(resp.citations) >= 1

        doc_ids = {c.document_id for c in resp.citations}
        assert "pmjay_operational_guidelines" in doc_ids

    def test_production_service_navigates_mjpjay_scheme_query(self) -> None:
        """HealthcareNavigationService navigates Maharashtra MJPJAY query with citations."""
        service = create_production_navigation_service()
        req = HealthcareQueryRequest(
            message="What are the toll-free helpline numbers for Mahatma Jyotirao Phule Jan Arogya Yojana in Maharashtra?",
            language=SupportedLanguage.EN,
        )
        resp = service.navigate(req)

        assert resp.category == ResponseCategory.NORMAL
        assert resp.is_grounded is True
        assert resp.is_emergency is False
        assert len(resp.citations) >= 1

        doc_ids = {c.document_id for c in resp.citations}
        assert "mjpjay_integrated_guidelines" in doc_ids

    def test_production_service_emergency_precedence(self) -> None:
        """Emergency request immediately short-circuits in production service."""
        service = create_production_navigation_service()
        req = HealthcareQueryRequest(
            message="Severe chest pain and difficulty breathing, patient is turning blue",
            language=SupportedLanguage.EN,
        )
        resp = service.navigate(req)

        assert resp.category == ResponseCategory.EMERGENCY
        assert resp.is_emergency is True
        assert resp.is_grounded is False
        assert resp.citations == []

    def test_production_service_out_of_scope_abstains(self) -> None:
        """Tertiary clinical procedure returns structured abstention."""
        service = create_production_navigation_service()
        req = HealthcareQueryRequest(
            message="What is the cost of heart bypass surgery at private hospital?",
            language=SupportedLanguage.EN,
        )
        resp = service.navigate(req)

        assert resp.category == ResponseCategory.ABSTENTION
        assert resp.is_emergency is False
        assert resp.is_grounded is False
        assert resp.citations == []
