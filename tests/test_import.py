"""Проверки публичного импорта и согласованности метаданных пакета."""

from importlib.metadata import version

import threatstats


def test_package_import_and_version() -> None:
    """Установленный пакет экспортирует версию, совпадающую с метаданными."""
    assert threatstats.__version__ == "0.1.0"
    assert version("threatstats") == threatstats.__version__
    assert len(threatstats.__all__) == len(set(threatstats.__all__))
    for name in threatstats.__all__:
        assert hasattr(threatstats, name)


def test_import_does_not_load_gui() -> None:
    """В отдельном процессе импорт ядра не загружает GUI/визуализацию."""
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-I", "-c", (
            "import sys, threatstats; "
            "assert not {'tkinter', 'matplotlib.pyplot', 'matplotlib'} "
            "& sys.modules.keys()"
        )],
        check=True,
    )
