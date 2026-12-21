"""Реальные скриншоты Tk под Xvfb, без макетов и подмены результатов.

Из корня с доступным DISPLAY:
python tests/demo/capture_app.py --output /path/to/screenshots
"""

import argparse
import os
from pathlib import Path
import sys
import time
import tkinter as tk

from PIL import ImageGrab

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from demo.app import Application
from demo.logic import PLOTS


def wait(app: Application, errors: list[str]) -> None:
    deadline = time.monotonic() + 30
    while app.session.busy and time.monotonic() < deadline:
        app.root.update()
        time.sleep(0.01)
    app.root.update()
    if errors or app.session.busy:
        raise RuntimeError(f"Не удалось подготовить окно: {errors}")


def main() -> None:
    """Выполнить расчёт, построить график и снять пять настоящих вкладок."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    app = Application(root)
    errors: list[str] = []
    app._show_error = errors.append
    try:
        root.update()
        app.run_button.invoke()
        wait(app, errors)
        app.notebook.select(3)
        root.update()
        app.vars["plot"].set(PLOTS[2])
        app.plot()
        wait(app, errors)
        for index, name in enumerate(
            (
                "01-modeling",
                "02-statistics",
                "03-risk",
                "04-visualization",
                "05-about",
            )
        ):
            app.notebook.select(index)
            root.update()
            root.update_idletasks()
            x, y = root.winfo_rootx(), root.winfo_rooty()
            screenshot = ImageGrab.grab(
                bbox=(x, y, x + root.winfo_width(), y + root.winfo_height()),
                xdisplay=os.environ.get("DISPLAY"),
            )
            path = args.output / f"{name}.png"
            screenshot.save(path)
            print(path)
    finally:
        app.close()


if __name__ == "__main__":
    main()
