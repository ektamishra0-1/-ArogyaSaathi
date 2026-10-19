"""ArogyaSaathi Answer Synthesis Package.

Provides deterministic, testable grounded-context assembly, provenance verification,
and anti-injection prompt preparation for public health navigation.
"""

from app.synthesis.context_builder import (
    DEFAULT_SAFETY_DISCLAIMER,
    DEFAULT_SYSTEM_INSTRUCTIONS,
    GroundedContextBuilder,
    build_grounded_context,
    extract_substantive_tokens,
)

__all__ = [
    "DEFAULT_SAFETY_DISCLAIMER",
    "DEFAULT_SYSTEM_INSTRUCTIONS",
    "GroundedContextBuilder",
    "build_grounded_context",
    "extract_substantive_tokens",
]
