"""Unit tests for document manifest, provenance schemas, and integrity verification.

Tests cover:
1. Successful loading of the initial manifest.
2. Duplicate document ID rejection.
3. Invalid SHA-256 format rejection.
4. Rejection of verified documents missing verification basis.
5. Rejection of synthetic documents masquerading as verified official policy.
6. Rejection of indexed documents that violate download/verification prerequisites.
7. Missing local file reporting without document status mutation.
8. Accurate SHA-256 computation for temporary test files.
9. Expected-checksum match and mismatch detection.
10. Rejection of directory traversal and absolute document paths.
11. Confirmation of the IPHS 2022 candidate's scope (strictly SHC_HWC and UHWC).
"""

import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.ingestion.manifest_loader import ChecksumStatus, ManifestLoader
from app.schemas.documents import DocumentMetadata, DocumentRegistry, FacilityTier


class TestDocumentMetadataValidation:
    """Test validation constraints on DocumentMetadata records."""

    def test_valid_minimal_document_metadata(self) -> None:
        """A valid candidate document metadata record passes validation."""
        doc = DocumentMetadata(
            document_id="test_doc_01",
            title="Operational Guideline for Sub-Health Centres",
            authoritative_source_url="https://example.gov.in/guidelines.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
        )
        assert doc.document_id == "test_doc_01"
        assert doc.is_downloaded is False
        assert doc.is_verified is False
        assert doc.is_indexed is False
        assert doc.is_synthetic_demo is False
        assert doc.facility_tier_scope == [FacilityTier.SHC_HWC]

    @pytest.mark.parametrize(
        "invalid_hash",
        [
            "abc",  # Too short
            "g" * 64,  # Non-hex character 'g'
            "a" * 65,  # Too long (65 chars)
            "A" * 63,  # Too short (63 chars)
            "1234567890abcdef" * 3,  # 48 chars
        ],
    )
    def test_invalid_sha256_rejected(self, invalid_hash: str) -> None:
        """SHA-256 strings not conforming to 64 hexadecimal characters must be rejected."""
        with pytest.raises(ValidationError) as exc_info:
            DocumentMetadata(
                document_id="invalid_hash_doc",
                title="Test Document",
                authoritative_source_url="https://example.gov.in/doc.pdf",
                facility_tier_scope=[FacilityTier.SHC_HWC],
                expected_sha256=invalid_hash,
            )
        assert "SHA-256 checksum must contain exactly 64 hexadecimal characters" in str(
            exc_info.value
        )

    def test_valid_sha256_accepted_and_normalized(self) -> None:
        """A valid 64-hex SHA-256 hash is accepted and lowercased."""
        valid_hash_upper = "A" * 64
        doc = DocumentMetadata(
            document_id="valid_hash_doc",
            title="Test Document",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            expected_sha256=valid_hash_upper,
        )
        assert doc.expected_sha256 == "a" * 64

    def test_verified_document_requires_verification_basis(self) -> None:
        """A document marked as verified must have a documented verification basis."""
        # Missing basis
        with pytest.raises(ValidationError) as exc_1:
            DocumentMetadata(
                document_id="unsubstantiated_verified_doc",
                title="Verified Doc",
                authoritative_source_url="https://example.gov.in/doc.pdf",
                facility_tier_scope=[FacilityTier.SHC_HWC],
                is_verified=True,
                verification_basis=None,
            )
        assert "must specify an explicit 'verification_basis'" in str(exc_1.value)

        # Blank whitespace basis
        with pytest.raises(ValidationError) as exc_2:
            DocumentMetadata(
                document_id="unsubstantiated_verified_doc_blank",
                title="Verified Doc",
                authoritative_source_url="https://example.gov.in/doc.pdf",
                facility_tier_scope=[FacilityTier.SHC_HWC],
                is_verified=True,
                verification_basis="   ",
            )
        assert "must specify an explicit 'verification_basis'" in str(exc_2.value)

        # Valid basis passes
        doc_valid = DocumentMetadata(
            document_id="substantiated_verified_doc",
            title="Verified Doc",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            is_verified=True,
            verification_basis="Verified against Ministry of Health and Family Welfare official gazette.",
        )
        assert doc_valid.is_verified is True

    def test_synthetic_demo_document_cannot_be_verified_official(self) -> None:
        """Synthetic demo data must never be marked as verified official policy."""
        with pytest.raises(ValidationError) as exc_info:
            DocumentMetadata(
                document_id="synthetic_claimed_official",
                title="Synthetic Demonstration Document",
                authoritative_source_url="https://example.com/demo.pdf",
                facility_tier_scope=[FacilityTier.SHC_HWC],
                is_synthetic_demo=True,
                synthetic_demo_label="SYNTHETIC DEMO DATA, NOT REAL POLICY",
                is_verified=True,
                verification_basis="Attempted synthetic verification",
            )
        assert (
            "synthetic demo document must NEVER be represented as a verified official document"
            in str(exc_info.value)
        )

    def test_synthetic_demo_document_requires_mandatory_label(self) -> None:
        """Synthetic demo documents must be explicitly labelled with the required disclaimer."""
        with pytest.raises(ValidationError) as exc_info:
            DocumentMetadata(
                document_id="synthetic_unlabelled",
                title="Synthetic Demonstration Document",
                authoritative_source_url="https://example.com/demo.pdf",
                facility_tier_scope=[FacilityTier.SHC_HWC],
                is_synthetic_demo=True,
                synthetic_demo_label="Just a test file",
            )
        assert "SYNTHETIC DEMO DATA, NOT REAL POLICY" in str(exc_info.value)

        # Properly labelled synthetic document succeeds
        synthetic_doc = DocumentMetadata(
            document_id="synthetic_proper",
            title="Synthetic Demonstration Document",
            authoritative_source_url="https://example.com/demo.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            is_synthetic_demo=True,
            synthetic_demo_label="SYNTHETIC DEMO DATA, NOT REAL POLICY - for offline pipeline testing",
        )
        assert synthetic_doc.is_synthetic_demo is True

    def test_indexed_document_prerequisites(self) -> None:
        """A document cannot be marked indexed without being both downloaded and verified."""
        # Indexed but not downloaded
        with pytest.raises(ValidationError) as exc_1:
            DocumentMetadata(
                document_id="prematurely_indexed_1",
                title="Premature Index Doc",
                authoritative_source_url="https://example.gov.in/doc.pdf",
                facility_tier_scope=[FacilityTier.SHC_HWC],
                is_downloaded=False,
                is_verified=True,
                verification_basis="Official State Portal publication",
                is_indexed=True,
            )
        assert "cannot be marked as indexed without having been downloaded" in str(exc_1.value)

        # Indexed but not verified
        with pytest.raises(ValidationError) as exc_2:
            DocumentMetadata(
                document_id="prematurely_indexed_2",
                title="Premature Index Doc",
                authoritative_source_url="https://example.gov.in/doc.pdf",
                facility_tier_scope=[FacilityTier.SHC_HWC],
                is_downloaded=True,
                is_verified=False,
                is_indexed=True,
            )
        assert "cannot be marked as indexed without having been verified" in str(exc_2.value)

        # Fully substantiated indexed document succeeds
        indexed_doc = DocumentMetadata(
            document_id="properly_indexed",
            title="Properly Indexed Doc",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            is_downloaded=True,
            is_verified=True,
            verification_basis="Cross-referenced with Directorate of Health Services Maharashtra registry",
            is_indexed=True,
        )
        assert indexed_doc.is_indexed is True


class TestDocumentRegistryValidation:
    """Test validation constraints on DocumentRegistry collections."""

    def test_duplicate_document_ids_rejected(self) -> None:
        """DocumentRegistry must reject manifests containing duplicate document_id values."""
        doc1 = DocumentMetadata(
            document_id="duplicate_id",
            title="First Version",
            authoritative_source_url="https://example.gov.in/v1.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
        )
        doc2 = DocumentMetadata(
            document_id="duplicate_id",
            title="Second Version",
            authoritative_source_url="https://example.gov.in/v2.pdf",
            facility_tier_scope=[FacilityTier.UHWC],
        )
        with pytest.raises(ValidationError) as exc_info:
            DocumentRegistry(documents=[doc1, doc2])
        assert "Duplicate document IDs found in registry" in str(exc_info.value)

    def test_get_document_by_id(self) -> None:
        """DocumentRegistry.get_document returns matching entry or None."""
        doc = DocumentMetadata(
            document_id="doc_alpha",
            title="Alpha Guideline",
            authoritative_source_url="https://example.gov.in/alpha.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
        )
        registry = DocumentRegistry(documents=[doc])
        assert registry.get_document("doc_alpha") == doc
        assert registry.get_document("non_existent") is None


class TestManifestLoaderAndIntegrity:
    """Test ManifestLoader reading, checksum computation, and path traversal defense."""

    def test_load_initial_production_manifest(self) -> None:
        """The actual production manifest in backend/data must load cleanly and match IPHS constraints."""
        loader = ManifestLoader()
        registry = loader.load_manifest()

        assert len(registry.documents) == 8
        iphs_doc = registry.get_document("iphs_2022_shc_hwc_uhwc")
        assert iphs_doc is not None

        # Verify stable document ID and title preserving Volume-IV
        assert iphs_doc.document_id == "iphs_2022_shc_hwc_uhwc"
        assert "(Volume-IV)" in iphs_doc.title

        # Verify exact scope is restricted to SHC_HWC and UHWC
        assert set(iphs_doc.facility_tier_scope) == {FacilityTier.SHC_HWC, FacilityTier.UHWC}
        assert FacilityTier.PHC not in iphs_doc.facility_tier_scope
        assert FacilityTier.CHC not in iphs_doc.facility_tier_scope
        assert FacilityTier.DH not in iphs_doc.facility_tier_scope

        # Verify downloaded and verified, but not indexed
        assert iphs_doc.is_downloaded is True
        assert iphs_doc.is_verified is True
        assert iphs_doc.is_indexed is False
        assert iphs_doc.is_synthetic_demo is False

        # Verify relative path, checksum, and verification basis
        assert iphs_doc.local_relative_path == "iphs_2022_shc_hwc_uhwc.pdf"
        assert (
            iphs_doc.expected_sha256
            == "8305677d7a095e8fb270d77d6f09bbd1dfe6b2b1606383ac7a6b0821da86dc54"
        )
        assert iphs_doc.verification_basis is not None
        assert "NHSRC" in iphs_doc.verification_basis

        # Verify authoritative source URL matches NHSRC official link
        expected_url = (
            "https://nhsrcindia.org/sites/default/files/"
            "SHC-HWC%20%26%20UHWC%20IPHS%202022%20Guidelines%20pdf.pdf"
        )
        assert iphs_doc.authoritative_source_url == expected_url

        # Verify candidate document iphs_2022_phc_uphc
        phc_doc = registry.get_document("iphs_2022_phc_uphc")
        assert phc_doc is not None
        assert phc_doc.document_id == "iphs_2022_phc_uphc"
        assert "(Volume-III)" in phc_doc.title
        assert phc_doc.facility_tier_scope == [FacilityTier.PHC]
        assert phc_doc.is_downloaded is True
        assert phc_doc.is_verified is True
        assert phc_doc.is_indexed is False
        assert phc_doc.is_synthetic_demo is False
        assert phc_doc.local_relative_path == "iphs_2022_phc_uphc.pdf"
        assert (
            phc_doc.expected_sha256
            == "a214d1bc8daf5fb193e5389a48e36c96591527c78aedb0d48774969ac0895ff5"
        )
        assert phc_doc.verification_basis is not None
        assert "NHSRC" in phc_doc.verification_basis
        assert (
            phc_doc.authoritative_source_url
            == "https://nhsrcindia.org/sites/default/files/PHC%20IPHS_2022_Guideline_pdf.pdf"
        )

        # Verify candidate document iphs_2022_chc_uchc
        chc_doc = registry.get_document("iphs_2022_chc_uchc")
        assert chc_doc is not None
        assert chc_doc.document_id == "iphs_2022_chc_uchc"
        assert "(Volume-II)" in chc_doc.title
        assert chc_doc.facility_tier_scope == [FacilityTier.CHC]
        assert chc_doc.is_downloaded is True
        assert chc_doc.is_verified is True
        assert chc_doc.is_indexed is False
        assert chc_doc.expected_sha256 == (
            "c01e503333d18eb6330b382422f287e95382281c0717243db99bd4743c74bb46"
        )

        # Verify candidate document iphs_2022_sdh_dh
        sdh_doc = registry.get_document("iphs_2022_sdh_dh")
        assert sdh_doc is not None
        assert sdh_doc.document_id == "iphs_2022_sdh_dh"
        assert "(Volume-I)" in sdh_doc.title
        assert set(sdh_doc.facility_tier_scope) == {FacilityTier.SDH, FacilityTier.DH}
        assert sdh_doc.is_downloaded is True
        assert sdh_doc.is_verified is True
        assert sdh_doc.is_indexed is False
        assert sdh_doc.expected_sha256 == (
            "21274eb1362d583deaa4800560f6ca4e8dd7496cab87f252f06a68b64c5cbbdd"
        )

    def test_registered_iphs_document_integrity(self) -> None:
        """The registered IPHS document exists on disk, matches its expected SHA-256, and is verified."""
        loader = ManifestLoader()
        registry = loader.load_manifest()
        doc = registry.get_document("iphs_2022_shc_hwc_uhwc")
        assert doc is not None

        # Assert status invariants: downloaded and verified, not indexed
        assert doc.is_downloaded is True
        assert doc.is_verified is True
        assert doc.is_indexed is False
        assert doc.is_synthetic_demo is False

        # Assert facility scope
        assert set(doc.facility_tier_scope) == {FacilityTier.SHC_HWC, FacilityTier.UHWC}

        # Assert local file inspection confirms physical file existence and checksum match
        inspection = loader.inspect_local_file(doc)
        assert inspection.is_path_configured is True
        assert inspection.file_exists is True
        assert inspection.checksum_status == ChecksumStatus.MATCH
        assert inspection.calculated_sha256 == doc.expected_sha256
        assert inspection.calculated_sha256 == (
            "8305677d7a095e8fb270d77d6f09bbd1dfe6b2b1606383ac7a6b0821da86dc54"
        )

    def test_candidate_phc_document_integrity(self) -> None:
        """The registered candidate PHC document exists on disk, matches its SHA-256, and is verified."""
        loader = ManifestLoader()
        registry = loader.load_manifest()
        doc = registry.get_document("iphs_2022_phc_uphc")
        assert doc is not None

        # Assert status invariants: downloaded and verified, not indexed
        assert doc.is_downloaded is True
        assert doc.is_verified is True
        assert doc.is_indexed is False
        assert doc.is_synthetic_demo is False

        # Assert facility scope is strictly PHC
        assert doc.facility_tier_scope == [FacilityTier.PHC]

        # Assert physical file inspection
        inspection = loader.inspect_local_file(doc)
        assert inspection.is_path_configured is True
        assert inspection.file_exists is True
        assert inspection.checksum_status == ChecksumStatus.MATCH
        assert inspection.calculated_sha256 == doc.expected_sha256
        assert inspection.calculated_sha256 == (
            "a214d1bc8daf5fb193e5389a48e36c96591527c78aedb0d48774969ac0895ff5"
        )

    def test_candidate_chc_document_integrity(self) -> None:
        """The registered candidate CHC document exists on disk, matches its SHA-256, and is verified."""
        loader = ManifestLoader()
        registry = loader.load_manifest()
        doc = registry.get_document("iphs_2022_chc_uchc")
        assert doc is not None

        assert doc.is_downloaded is True
        assert doc.is_verified is True
        assert doc.is_indexed is False
        assert doc.is_synthetic_demo is False
        assert doc.facility_tier_scope == [FacilityTier.CHC]

        inspection = loader.inspect_local_file(doc)
        assert inspection.is_path_configured is True
        assert inspection.file_exists is True
        assert inspection.checksum_status == ChecksumStatus.MATCH
        assert inspection.calculated_sha256 == doc.expected_sha256
        assert inspection.calculated_sha256 == (
            "c01e503333d18eb6330b382422f287e95382281c0717243db99bd4743c74bb46"
        )

    def test_candidate_sdh_dh_document_integrity(self) -> None:
        """The registered candidate SDH-DH document exists on disk, matches its SHA-256, and is verified."""
        loader = ManifestLoader()
        registry = loader.load_manifest()
        doc = registry.get_document("iphs_2022_sdh_dh")
        assert doc is not None

        assert doc.is_downloaded is True
        assert doc.is_verified is True
        assert doc.is_indexed is False
        assert doc.is_synthetic_demo is False
        assert set(doc.facility_tier_scope) == {FacilityTier.SDH, FacilityTier.DH}

        inspection = loader.inspect_local_file(doc)
        assert inspection.is_path_configured is True
        assert inspection.file_exists is True
        assert inspection.checksum_status == ChecksumStatus.MATCH
        assert inspection.calculated_sha256 == doc.expected_sha256
        assert inspection.calculated_sha256 == (
            "21274eb1362d583deaa4800560f6ca4e8dd7496cab87f252f06a68b64c5cbbdd"
        )

    def test_registered_pmjay_operational_guidelines_integrity(self) -> None:
        """The registered PM-JAY operational guidelines document exists on disk, matches its SHA-256, and is verified."""
        loader = ManifestLoader()
        registry = loader.load_manifest()
        doc = registry.get_document("pmjay_operational_guidelines")
        assert doc is not None

        assert doc.is_downloaded is True
        assert doc.is_verified is True
        assert doc.is_indexed is False
        assert doc.is_synthetic_demo is False
        assert doc.healthcare_domain == "GOVERNMENT_SCHEMES"

        inspection = loader.inspect_local_file(doc)
        assert inspection.is_path_configured is True
        assert inspection.file_exists is True
        assert inspection.checksum_status == ChecksumStatus.MATCH
        assert inspection.calculated_sha256 == doc.expected_sha256
        assert inspection.calculated_sha256 == (
            "7e4e1baca9bfd856cd25264f39d7fd6e2a34e7324354586d45aa08e1b929ce0a"
        )

    def test_registered_pmjay_pmam_guidelines_integrity(self) -> None:
        """The registered PMAM guidelines document exists on disk, matches its SHA-256, and is verified."""
        loader = ManifestLoader()
        registry = loader.load_manifest()
        doc = registry.get_document("pmjay_pmam_guidelines")
        assert doc is not None

        assert doc.is_downloaded is True
        assert doc.is_verified is True
        assert doc.is_indexed is False
        assert doc.is_synthetic_demo is False
        assert doc.healthcare_domain == "GOVERNMENT_SCHEMES"

        inspection = loader.inspect_local_file(doc)
        assert inspection.is_path_configured is True
        assert inspection.file_exists is True
        assert inspection.checksum_status == ChecksumStatus.MATCH
        assert inspection.calculated_sha256 == doc.expected_sha256
        assert inspection.calculated_sha256 == (
            "20968cd64ee9b2b0a60e3639ad87e3ca7426ff20232d27f689a73cbff3767f09"
        )

    def test_registered_mjpjay_integrated_guidelines_integrity(self) -> None:
        """The registered MJPJAY guidelines document exists on disk, matches its SHA-256, and is verified."""
        loader = ManifestLoader()
        registry = loader.load_manifest()
        doc = registry.get_document("mjpjay_integrated_guidelines")
        assert doc is not None

        assert doc.is_downloaded is True
        assert doc.is_verified is True
        assert doc.is_indexed is False
        assert doc.is_synthetic_demo is False
        assert doc.healthcare_domain == "GOVERNMENT_SCHEMES"
        assert doc.geographic_scope == "MAHARASHTRA"

        inspection = loader.inspect_local_file(doc)
        assert inspection.is_path_configured is True
        assert inspection.file_exists is True
        assert inspection.checksum_status == ChecksumStatus.MATCH
        assert inspection.calculated_sha256 == doc.expected_sha256
        assert inspection.calculated_sha256 == (
            "f2311a3a29ceb646c0472bb330104cbfe92fe24d52f0634373bad4c8c9412f82"
        )

    def test_registered_mjpjay_gr_2025_integrity(self) -> None:
        """The registered MJPJAY GR 2025 document exists on disk, matches its SHA-256, and is verified."""
        loader = ManifestLoader()
        registry = loader.load_manifest()
        doc = registry.get_document("mjpjay_gr_2025")
        assert doc is not None

        assert doc.is_downloaded is True
        assert doc.is_verified is True
        assert doc.is_indexed is False
        assert doc.is_synthetic_demo is False
        assert doc.healthcare_domain == "GOVERNMENT_SCHEMES"
        assert doc.geographic_scope == "MAHARASHTRA"

        inspection = loader.inspect_local_file(doc)
        assert inspection.is_path_configured is True
        assert inspection.file_exists is True
        assert inspection.checksum_status == ChecksumStatus.MATCH
        assert inspection.calculated_sha256 == doc.expected_sha256
        assert inspection.calculated_sha256 == (
            "6b15336b916e9ed8c27aa0fc32663e256706c5cf1affa67c2cc2a12a7bb9ddac"
        )

    def test_missing_manifest_file_raises_error(self, tmp_path: Path) -> None:
        """Attempting to load a nonexistent manifest file raises FileNotFoundError."""
        loader = ManifestLoader(data_dir=tmp_path)
        with pytest.raises(FileNotFoundError) as exc_info:
            loader.load_manifest()
        assert "Document manifest not found" in str(exc_info.value)

    def test_missing_local_file_inspection_does_not_mutate_document(self) -> None:
        """Inspecting a missing local file reports absence without mutating document state."""
        loader = ManifestLoader()
        doc = DocumentMetadata(
            document_id="missing_file_doc",
            title="Missing File Guideline",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="nonexistent_folder/missing.pdf",
            is_downloaded=False,
            is_verified=False,
        )

        inspection = loader.inspect_local_file(doc)
        assert inspection.is_path_configured is True
        assert inspection.file_exists is False
        assert inspection.checksum_status == ChecksumStatus.FILE_MISSING
        assert inspection.calculated_sha256 is None

        # Document object state remains completely unmutated
        assert doc.is_downloaded is False
        assert doc.is_verified is False
        assert doc.is_indexed is False

    def test_unconfigured_path_inspection(self) -> None:
        """A document without local_relative_path reports path not configured."""
        loader = ManifestLoader()
        doc = DocumentMetadata(
            document_id="unconfigured_doc",
            title="Unconfigured Guideline",
            authoritative_source_url="https://example.gov.in/doc.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path=None,
        )
        inspection = loader.inspect_local_file(doc)
        assert inspection.is_path_configured is False
        assert inspection.file_exists is False
        assert inspection.checksum_status == ChecksumStatus.NO_EXPECTED_CHECKSUM

    def test_sha256_computation_and_matching(self, tmp_path: Path) -> None:
        """Verifies accurate SHA-256 calculation, match detection, and mismatch detection."""
        loader = ManifestLoader(data_dir=tmp_path)

        # Create temporary sample file
        content = b"ArogyaSaathi public healthcare navigation testing content\n"
        sample_file = tmp_path / "sample_guideline.txt"
        sample_file.write_bytes(content)

        expected_hash = hashlib.sha256(content).hexdigest()
        assert loader.compute_sha256(sample_file) == expected_hash

        # Case A: Checksum matches
        doc_matching = DocumentMetadata(
            document_id="matching_doc",
            title="Matching Guideline",
            authoritative_source_url="https://example.gov.in/match.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="sample_guideline.txt",
            expected_sha256=expected_hash,
        )
        inspection_match = loader.inspect_local_file(doc_matching)
        assert inspection_match.file_exists is True
        assert inspection_match.calculated_sha256 == expected_hash
        assert inspection_match.checksum_status == ChecksumStatus.MATCH

        # Case B: Checksum mismatches
        doc_mismatched = DocumentMetadata(
            document_id="mismatch_doc",
            title="Mismatch Guideline",
            authoritative_source_url="https://example.gov.in/mismatch.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="sample_guideline.txt",
            expected_sha256="0" * 64,
        )
        inspection_mismatch = loader.inspect_local_file(doc_mismatched)
        assert inspection_mismatch.file_exists is True
        assert inspection_mismatch.checksum_status == ChecksumStatus.MISMATCH

        # Case C: No expected checksum recorded
        doc_no_expected = DocumentMetadata(
            document_id="no_expected_doc",
            title="No Expected Hash Guideline",
            authoritative_source_url="https://example.gov.in/no_hash.pdf",
            facility_tier_scope=[FacilityTier.SHC_HWC],
            local_relative_path="sample_guideline.txt",
            expected_sha256=None,
        )
        inspection_no_expected = loader.inspect_local_file(doc_no_expected)
        assert inspection_no_expected.file_exists is True
        assert inspection_no_expected.checksum_status == ChecksumStatus.NO_EXPECTED_CHECKSUM

    def test_compute_sha256_missing_file_raises_error(self, tmp_path: Path) -> None:
        """compute_sha256 raises FileNotFoundError for non-existent file path."""
        loader = ManifestLoader(data_dir=tmp_path)
        with pytest.raises(FileNotFoundError):
            loader.compute_sha256(tmp_path / "nonexistent.file")

    def test_path_traversal_rejection(self, tmp_path: Path) -> None:
        """Directory traversal attempts and absolute paths must be rejected."""
        loader = ManifestLoader(data_dir=tmp_path)

        # Path traversal using '..' escaping data_dir
        with pytest.raises(ValueError) as exc_1:
            loader.resolve_document_path("../secret_system_file.txt")
        assert "escapes data directory" in str(exc_1.value)

        # Deep traversal
        with pytest.raises(ValueError) as exc_2:
            loader.resolve_document_path("subfolder/../../escaped.txt")
        assert "escapes data directory" in str(exc_2.value)

        # Absolute path rejected
        with pytest.raises(ValueError) as exc_3:
            loader.resolve_document_path("/etc/passwd")
        assert "must be relative to data directory" in str(exc_3.value)
