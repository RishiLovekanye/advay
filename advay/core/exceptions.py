"""Domain-specific exceptions for ADVAY."""


class AdvayError(Exception):
    """Base exception for all ADVAY errors."""


class SchemaValidationError(AdvayError):
    """Raised when dataset columns, types, or label schemas violate contracts."""


class LeakageError(AdvayError):
    """Raised when target leakage, post-index features, or patient overlap is detected."""


class TimestampValidationError(AdvayError):
    """Raised when encounter or outcome timestamps are missing or temporally invalid."""


class DataGovernanceError(AdvayError):
    """Raised when data governance boundaries (e.g. PHI/unlicensed data) are violated."""


class ArtifactIntegrityError(AdvayError):
    """Raised when serialized artifact checksums or manifests fail verification."""


class SafetyBoundaryError(AdvayError):
    """Raised when experimental research output or oversight contracts are violated."""
