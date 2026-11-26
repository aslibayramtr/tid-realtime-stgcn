"""Grafik ve konsol ciktisini outputs altina kaydeder."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, TextIO


def figure_dir(script_path: Path, root: Path) -> Path:
    folder = root / "outputs" / "figures" / script_path.stem
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_figure(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return path


def save_open_figures(folder: Path) -> List[Path]:
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for number in plt.get_fignums():
        fig = plt.figure(number)
        path = folder / f"figure_{number:02d}.png"
        save_figure(fig, path)
        saved.append(path)
    return saved


def render_terminal_png(text: str, path: Path, title: str = "") -> Path:
    import matplotlib.pyplot as plt

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if title:
        lines = [title, ""] + lines
    if not lines:
        lines = [""]
    width = min(120, max(48, max(len(line) for line in lines)))
    wrapped: List[str] = []
    for line in lines:
        if len(line) <= width:
            wrapped.append(line)
            continue
        for start in range(0, len(line), width):
            wrapped.append(line[start : start + width])
    fig_h = max(3.0, 0.22 * len(wrapped) + 0.8)
    fig_w = max(8.0, width * 0.11)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("#1e1e1e")
    ax.set_facecolor("#1e1e1e")
    ax.set_axis_off()
    ax.text(
        0.01,
        0.99,
        "\n".join(wrapped),
        color="#d4d4d4",
        fontfamily="Consolas",
        fontsize=8,
        va="top",
        ha="left",
        transform=ax.transAxes,
    )
    save_figure(fig, path)
    plt.close(fig)
    return path


class StdoutTee:
    def __init__(self, stream: TextIO, log_path: Path) -> None:
        self.stream = stream
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = log_path.open("w", encoding="utf-8")
        self.parts: List[str] = []

    def write(self, data: str) -> int:
        self.stream.write(data)
        self.file.write(data)
        self.parts.append(data)
        return len(data)

    def flush(self) -> None:
        self.stream.flush()
        self.file.flush()

    def isatty(self) -> bool:
        return False

    def text(self) -> str:
        return "".join(self.parts)

    def close(self) -> None:
        self.file.close()


def finish_script(script_path: Path, root: Path, tee: StdoutTee, prompt: str) -> None:
    folder = figure_dir(script_path, root)
    save_open_figures(folder)
    render_terminal_png(tee.text(), folder / "terminal_cikti.png", title=script_path.name)
    sys.stdout = tee.stream
    tee.close()
    try:
        input(prompt)
    except EOFError:
        print(prompt)
