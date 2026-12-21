"""Round-trip файлов, проверка метаданных и целостности при ошибках."""

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from threatstats import (
    SimulationResult,
    BernoulliThreat,
    ConstantLoss,
    UniformLoss,
    LognormalLoss,
    PoissonThreat,
    simulate,
    load_csv,
    export_csv,
    export_json,
    export_png,
    plot_distribution,
    expected_loss,
    exceedance_probability,
)
from threatstats.io import _publish


def example() -> SimulationResult:
    return simulate(
        [
            BernoulliThreat(0.5, ConstantLoss(100), "руб.", "год"),
            PoissonThreat(2, UniformLoss(10, 20), "руб.", "год"),
            BernoulliThreat(0.1, LognormalLoss(2, 0.5), "руб.", "год"),
        ],
        100,
        seed=42,
    )


def test_csv_json_round_trip_precision_metadata(tmp_path: Path) -> None:
    original = example()
    path, report_path = export_csv(
        original, tmp_path / "ущерб.csv", thresholds=[0, 100]
    )
    loaded = load_csv(path, currency="руб.", period="год")
    np.testing.assert_array_equal(loaded.losses, original.losses)
    assert not loaded.losses.flags.writeable
    assert loaded.currency == "руб." and loaded.period == "год"
    assert expected_loss(loaded) == expected_loss(original)
    assert exceedance_probability(loaded, 100) == exceedance_probability(
        original, 100
    )
    rows = path.read_text(encoding="utf-8").splitlines()
    assert rows[0] == "iteration,loss" and rows[1].startswith("1,")
    doc = json.loads(report_path.read_text(encoding="utf-8"))
    meta = doc["metadata"]
    assert doc["schema_version"] == 1 and doc["sample_csv"] == "ущерб.csv"
    assert meta["seed"] == 42 and meta["rng"] == "PCG64"
    assert meta["n_simulations"] == 100
    assert meta["currency"] == "руб." and meta["period"] == "год"
    assert meta["algorithm"] == original.metadata.algorithm
    assert meta["numpy_version"] == original.metadata.numpy_version
    assert meta["assumptions"] == list(original.metadata.assumptions)
    assert doc["model"][0]["type"] == "BernoulliThreat"
    assert doc["model"][1]["parameters"]["loss"]["type"] == "UniformLoss"
    assert doc["model"][2]["parameters"]["loss"]["parameters"]["sigma"] == 0.5
    assert doc["summary"]["mean"] == expected_loss(original).estimate
    assert (
        doc["thresholds"][1]["successes"]
        == exceedance_probability(original, 100).successes
    )
    assert "руб." in report_path.read_text(encoding="utf-8")


def test_float64_bit_round_trip_and_singleton_report(tmp_path: Path) -> None:
    values = np.array(
        [-0.0, np.nextafter(0.0, 1.0), np.nextafter(1.0, 2.0), 2.0**50]
    )
    path, _ = export_csv(
        values, tmp_path / "точность.csv", currency="RUB", period="year"
    )
    loaded = load_csv(path, currency="RUB", period="year")
    np.testing.assert_array_equal(
        loaded.losses.view(np.uint64), values.view(np.uint64)
    )
    report = export_json(
        [0], tmp_path / "один.json", currency="RUB", period="year"
    )
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["summary"]["ddof"] == 0
    assert data["confidence_intervals"]["mean_loss"] is None
    assert data["model"] == [] and data["sample_csv"] is None


def test_csv_bom_delimiter_extra_columns_and_exponents(tmp_path: Path) -> None:
    path = tmp_path / "кодировка.csv"
    path.write_text(
        "номер;урон;комментарий\n1;1.25e2;пример\n2; .5 ;текст\n",
        encoding="utf-8-sig",
    )
    loaded = load_csv(
        path, column="урон", delimiter=";", currency="RUB", period="day"
    )
    np.testing.assert_array_equal(loaded.losses, [125, 0.5])


@pytest.mark.parametrize(
    "text", ["", "\n", "loss\n", "x\n1\n", "loss,loss\n1,2\n", ",loss\n1,2\n"]
)
def test_invalid_header_or_empty_file(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv(path, currency="RUB", period="year")


@pytest.mark.parametrize(
    "row", ["", "NaN", "Inf", "-1", "1e999", "1_000", "abc", "1,2", "1j"]
)
def test_bad_csv_rows_report_line(tmp_path: Path, row: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("loss\n1\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="строка 3"):
        load_csv(path, currency="RUB", period="year")


def test_bad_csv_syntax_and_encoding(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    for content in [b'loss\n"1', "ущерб\n1\n".encode("cp1251")]:
        path.write_bytes(content)
        with pytest.raises(ValueError, match="UTF-8"):
            load_csv(path, currency="RUB", period="year")


@pytest.mark.parametrize("delimiter", ["", "xx", "\n", '"', 1])
def test_invalid_delimiter(tmp_path: Path, delimiter: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        load_csv(
            tmp_path / "a.csv",
            currency="RUB",
            period="year",
            delimiter=delimiter,
        )


def test_existing_files_protection_and_explicit_overwrite(
    tmp_path: Path,
) -> None:
    result = example()
    path, companion = export_csv(result, tmp_path / "a.csv")
    old = path.read_bytes(), companion.read_bytes()
    with pytest.raises(FileExistsError):
        export_csv(result, path)
    assert (path.read_bytes(), companion.read_bytes()) == old
    path.unlink()
    with pytest.raises(FileExistsError):
        export_csv(result, path)
    assert not path.exists()  # Существующий JSON не оставляет частичный CSV.
    export_csv(result, path, overwrite=True)
    with pytest.raises(FileExistsError):
        export_json(result, companion)
    export_json(result, companion, overwrite=True, csv_path=path)
    doc = json.loads(companion.read_text(encoding="utf-8"))
    assert doc["sample_csv"] == "a.csv"


def test_json_reference_must_match_sample(tmp_path: Path) -> None:
    csv_path, _ = export_csv(
        [1, 2], tmp_path / "a.csv", currency="RUB", period="year"
    )
    with pytest.raises(ValueError, match="CSV"):
        export_json(
            [2, 1],
            tmp_path / "b.json",
            currency="RUB",
            period="year",
            csv_path=csv_path,
        )
    assert not (tmp_path / "b.json").exists()


@pytest.mark.parametrize(
    "kind",
    [
        "n",
        "units",
        "seed",
        "budget",
        "huge_budget",
        "rng",
        "assumptions",
        "assumption_type",
        "metadata_type",
        "values",
    ],
)
def test_metadata_inconsistency_rejected_before_writes(
    tmp_path: Path, kind: str
) -> None:
    result = example()
    changes = {
        "n": {"n_simulations": 99},
        "units": {"currency": "USD"},
        "seed": {"seed": True},
        "budget": {"max_events": 0},
        "huge_budget": {"max_events": 10**400},
        "rng": {"rng": np.nan},
        "assumptions": {"assumptions": ()},
        "assumption_type": {"assumptions": (None,)},
    }
    if kind == "metadata_type":
        damaged = SimulationResult(result.losses, {})
    elif kind == "values":
        damaged = SimulationResult(np.full(100, -1.0), result.metadata)
    else:
        damaged = SimulationResult(
            result.losses, replace(result.metadata, **changes[kind])
        )
    with pytest.raises((TypeError, ValueError)):
        export_csv(damaged, tmp_path / "bad.csv")
    assert list(tmp_path.iterdir()) == []


def test_tampered_model_parameters_are_revalidated(tmp_path: Path) -> None:
    result = example()
    object.__setattr__(
        result.metadata.scenarios[0].loss, "amount", float("nan")
    )
    with pytest.raises(ValueError):
        export_json(result, tmp_path / "bad.json")


@pytest.mark.parametrize(
    "data", [[np.nan, 1], [np.inf, 1], [1e308, 1e308], []]
)
def test_json_never_contains_invalid_numbers(
    tmp_path: Path, data: Any
) -> None:
    with pytest.raises(ValueError):
        export_json(data, tmp_path / "a.json", currency="RUB", period="year")
    assert not (tmp_path / "a.json").exists()


def test_numpy_scalar_metadata_serialization(tmp_path: Path) -> None:
    result = example()
    meta = replace(
        result.metadata, seed=np.int64(42), max_events=np.int64(10000000)
    )
    path = export_json(
        SimulationResult(result.losses, meta), tmp_path / "n.json"
    )
    assert json.loads(path.read_text())["metadata"]["seed"] == 42


def test_png_signature_dpi_overwrite_and_invalid_figure(
    tmp_path: Path,
) -> None:
    fig = plot_distribution(example())
    path = export_png(fig, tmp_path / "график.png", dpi=100)
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    from PIL import Image

    with Image.open(path) as image:
        assert image.size == (900, 500)
    with pytest.raises(FileExistsError):
        export_png(fig, path)
    export_png(fig, path, overwrite=True)
    with pytest.raises(TypeError):
        export_png("not figure", path)
    with pytest.raises(ValueError):
        export_png(fig, path, dpi=0)


def test_failed_render_preserves_existing_file_and_cleans_staging(
    tmp_path: Path,
) -> None:
    fig = plot_distribution(example())
    path = tmp_path / "a.png"
    path.write_bytes(b"original")
    fig.axes[0].set_title(r"$\unknowncommand$")
    with pytest.raises(ValueError):
        export_png(fig, path, overwrite=True)
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_concurrent_destination_creation_rolls_back_pair(
    tmp_path: Path,
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"

    def write_first(path: Path) -> None:
        path.write_text("first")

    def write_second(path: Path) -> None:
        path.write_text("second")
        second.write_text(
            "concurrent"
        )  # Существующий файл появился до публикации.

    with pytest.raises(FileExistsError):
        _publish([(first, write_first), (second, write_second)], False)
    assert not first.exists() and second.read_text() == "concurrent"
    assert list(tmp_path.iterdir()) == [second]


def test_file_errors_paths_and_overwrite_type(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "missing.csv", currency="RUB", period="year")
    with pytest.raises(FileNotFoundError):
        export_json(example(), tmp_path / "нет" / "a.json")
    with pytest.raises(TypeError):
        export_json(example(), 123)
    with pytest.raises(ValueError):
        export_json(example(), tmp_path / "bad.txt")
    with pytest.raises(TypeError):
        export_json(example(), tmp_path / "a.json", overwrite=1)
    directory = tmp_path / "dir.json"
    directory.mkdir()
    with pytest.raises(OSError):
        export_json(example(), directory, overwrite=True)
    assert directory.is_dir()


def test_null_seed_and_whitespace_header(tmp_path: Path) -> None:
    result = simulate(BernoulliThreat(1, ConstantLoss(5), "RUB", "year"), 2)
    path = export_json(result, tmp_path / "entropy.json")
    assert json.loads(path.read_text())["metadata"]["seed"] is None
    csv_file = tmp_path / "header.csv"
    csv_file.write_text(" ,loss\nx,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="строка 1"):
        load_csv(csv_file, currency="RUB", period="year")
