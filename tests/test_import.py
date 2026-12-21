"""Проверки публичного импорта и согласованности метаданных пакета."""

from importlib.metadata import version

import threatstats


def test_package_import_and_version() -> None:
    """Установленный пакет экспортирует версию, совпадающую с метаданными."""
    assert threatstats.__version__ == "0.1.0"
    assert version("threatstats") == threatstats.__version__
    assert threatstats.__all__ == ["__version__"]
