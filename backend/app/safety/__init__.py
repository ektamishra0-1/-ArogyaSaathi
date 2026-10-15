"""ArogyaSaathi Safety Package.

Contains offline, deterministic guardrails for emergency triage detection,
privacy sanitization, and citation verification.
"""

from app.safety.emergency_detector import (
    EmergencyDetectionResult,
    EmergencyDetectionStatus,
    EmergencyIndicatorCategory,
    EmergencyRuleMatch,
    detect_emergency_indicators,
)

__all__ = [
    "EmergencyDetectionResult",
    "EmergencyDetectionStatus",
    "EmergencyIndicatorCategory",
    "EmergencyRuleMatch",
    "detect_emergency_indicators",
]
