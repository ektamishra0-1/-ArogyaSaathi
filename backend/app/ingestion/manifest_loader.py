"""Document manifest loader and local integrity inspector for ArogyaSaathi.

Enforces offline provenance verification, path traversal protection,
and deterministic SHA-256 file checksum validation.
"""

import hashlib
import json
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from app.schemas.documents import DocumentMetadata, DocumentRegistry


class ChecksumStatus(StrEnum):
    """Result of comparing calculated local file hash against expected manifest hash."""

    MATCH = "match"
    MISMATCH = "mismatch"
    NO_EXPECTED_CHECKSUM = "no_expected_checksum"
    FILE_MISSING = "file_missing"


class LocalFileInspection(BaseModel):
    """Result of inspecting a document's local file on disk without mutating registry state."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    document_id: str
    is_path_configured: bool
    resolved_path: Path | None = None
    file_exists: bool = False
    calculated_sha256: str | None = None
    expected_sha256: str | None = None
    checksum_status: ChecksumStatus = ChecksumStatus.NO_EXPECTED_CHECKSUM


class ManifestLoader:
    """Loads, validates, and inspects document manifest entries and local file integrity."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        """Initialize the loader with a base data directory root.

        Args:
            data_dir: Path to the data directory. Defaults to backend/data.
        """
        if data_dir is None:
            # backend/app/ingestion/manifest_loader.py -> backend/app/ingestion -> backend/app -> backend -> data
            self.data_dir = (Path(__file__).resolve().parent.parent.parent / "data").resolve()
        else:
            self.data_dir = Path(data_dir).resolve()

    def load_manifest(self, manifest_path: Path | str | None = None) -> DocumentRegistry:
        """Load and validate the document manifest JSON file.

        Args:
            manifest_path: Optional explicit path to document_manifest.json.

        Returns:
            Validated DocumentRegistry instance.

        Raises:
            FileNotFoundError: If the manifest file cannot be found.
            pydantic.ValidationError: If the manifest fails schema constraints.
        """
        target = (
            Path(manifest_path).resolve()
            if manifest_path
            else (self.data_dir / "document_manifest.json").resolve()
        )
        if not target.is_file():
            raise FileNotFoundError(f"Document manifest not found at: {target}")

        with open(target, encoding="utf-8") as f:
            raw_data = json.load(f)

        return DocumentRegistry.model_validate(raw_data)

    def resolve_document_path(self, relative_path: str) -> Path:
        """Resolve a document's local relative path and prevent directory traversal.

        Args:
            relative_path: Relative file path declared in DocumentMetadata.

        Returns:
            Absolute resolved Path within the allowed data directory.

        Raises:
            ValueError: If path is absolute or escapes the data directory.
        """
        rel = Path(relative_path)
        if rel.is_absolute():
            raise ValueError(
                f"Document path must be relative to data directory, got absolute path: {relative_path}"
            )

        resolved = (self.data_dir / rel).resolve()
        try:
            resolved.relative_to(self.data_dir)
        except ValueError as err:
            raise ValueError(
                f"Path traversal detected: '{relative_path}' escapes data directory '{self.data_dir}'."
            ) from err

        return resolved

    def compute_sha256(self, file_path: Path | str) -> str:
        """Compute the SHA-256 hexadecimal checksum of a local file in streaming blocks.

        Args:
            file_path: Local file path to read.

        Returns:
            64-character lowercase hexadecimal hash.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = Path(file_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"File not found for checksum computation: {path}")

        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                hasher.update(block)
        return hasher.hexdigest().lower()

    def inspect_local_file(self, doc: DocumentMetadata) -> LocalFileInspection:
        """Inspect the filesystem status of a document without modifying document state.

        Args:
            doc: DocumentMetadata instance to inspect.

        Returns:
            LocalFileInspection record detailing existence, path, and hash status.
        """
        if not doc.local_relative_path:
            return LocalFileInspection(
                document_id=doc.document_id,
                is_path_configured=False,
                resolved_path=None,
                file_exists=False,
                calculated_sha256=None,
                expected_sha256=doc.expected_sha256,
                checksum_status=ChecksumStatus.NO_EXPECTED_CHECKSUM
                if not doc.expected_sha256
                else ChecksumStatus.FILE_MISSING,
            )

        resolved_path = self.resolve_document_path(doc.local_relative_path)
        if not resolved_path.is_file():
            return LocalFileInspection(
                document_id=doc.document_id,
                is_path_configured=True,
                resolved_path=resolved_path,
                file_exists=False,
                calculated_sha256=None,
                expected_sha256=doc.expected_sha256,
                checksum_status=ChecksumStatus.FILE_MISSING,
            )

        calculated = self.compute_sha256(resolved_path)
        if not doc.expected_sha256:
            checksum_status = ChecksumStatus.NO_EXPECTED_CHECKSUM
        elif calculated.lower() == doc.expected_sha256.lower():
            checksum_status = ChecksumStatus.MATCH
        else:
            checksum_status = ChecksumStatus.MISMATCH

        return LocalFileInspection(
            document_id=doc.document_id,
            is_path_configured=True,
            resolved_path=resolved_path,
            file_exists=True,
            calculated_sha256=calculated,
            expected_sha256=doc.expected_sha256,
            checksum_status=checksum_status,
        )
