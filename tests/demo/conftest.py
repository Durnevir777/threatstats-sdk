"""Demo запускается из checkout, SDK — из установленного пакета."""

from pathlib import Path
import sys

# В пути только корень checkout с demo/. Каталог src/ не добавляется.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
