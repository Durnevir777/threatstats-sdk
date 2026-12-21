"""Статистические оценки и доверительные интервалы ThreatStats SDK."""

from .data import LossSample
from .io import load_csv, export_csv, export_json, export_png
from .visualization import (
    plot_distribution,
    plot_ecdf,
    plot_convergence,
    plot_exceedance,
)
from .models import (
    BernoulliThreat,
    PoissonThreat,
    ConstantLoss,
    UniformLoss,
    LognormalLoss,
)
from .simulation import ExperimentMetadata, SimulationResult, simulate
from .risk import (
    ExceedanceProbability,
    analytical_expected_loss,
    expected_loss,
    exceedance_probability,
)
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
    "LossSample",
    "load_csv",
    "export_csv",
    "export_json",
    "export_png",
    "plot_distribution",
    "plot_ecdf",
    "plot_convergence",
    "plot_exceedance",
    "BernoulliThreat",
    "PoissonThreat",
    "ConstantLoss",
    "UniformLoss",
    "LognormalLoss",
    "ExperimentMetadata",
    "SimulationResult",
    "simulate",
    "ExceedanceProbability",
    "analytical_expected_loss",
    "expected_loss",
    "exceedance_probability",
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
