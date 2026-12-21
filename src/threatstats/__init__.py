"""Статистические оценки и доверительные интервалы ThreatStats SDK."""

from .statistics import (
    ConfidenceInterval,
    DescriptiveStatistics,
    describe,
    maximum,
    mean,
    mean_confidence_interval,
    median,
    minimum,
    proportion_confidence_interval,
    quantile,
    standard_deviation,
    variance,
)

__version__: str = "0.1.0"

__all__: list[str] = [
    "__version__",
    "ConfidenceInterval",
    "DescriptiveStatistics",
    "describe",
    "mean",
    "median",
    "minimum",
    "maximum",
    "variance",
    "standard_deviation",
    "quantile",
    "mean_confidence_interval",
    "proportion_confidence_interval",
]
