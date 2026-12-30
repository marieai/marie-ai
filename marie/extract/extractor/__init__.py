"""Extractor module for field and row extraction."""

from typing import Any

__all__ = [
    "SchemaBasedExtractor",
    "SchemaField",
    "TrainingMode",
    "ExtractorFieldDataType",
    "ExtractorFieldMethod",
    "ExtractorFieldOccurrence",
    "ExtractionResult",
    "DocumentExtractionResult",
]


def __getattr__(name: str) -> Any:
    """Load the Torch-backed extractor only when one of its names is used."""
    if name not in __all__:
        raise AttributeError(name)
    from marie.extract.extractor import schema_extractor

    return getattr(schema_extractor, name)
