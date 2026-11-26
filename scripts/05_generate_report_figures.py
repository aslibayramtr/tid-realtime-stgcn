#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kayitli ST-GCN agirligindan on calisma rapor gorsellerini uretir."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep.dataset import AUTSLKeypointDataset  # noqa: E402
from src.graph.topology_46 import build_edge_list  # noqa: E402
from src.model.stgcn import STGCN_V46  # noqa: E402
from src.report.export import StdoutTee, figure_dir, render_terminal_png, save_figure  # noqa: E402

OUT = ROOT / "outputs" / "figures" / "on_calisma"
SAMPLE_VIDEOS = (
    "signer34_sample352_color.mp4",
    "signer27_sample402_color.mp4",
    "signer34_sample356_color.mp4",
    "signer14_sample408_color.mp4",
    "signer39_sample315_color.mp4",
    "signer39_sample288_color.mp4",
    "signer27_sample162_color.mp4",
    "signer34_sample389_color.mp4",
    "signer6_sample63_color.mp4",
    "signer30_sample83_color.mp4",
)
SKIP_DIRS = {".git", ".venv", ".cursor", ".qodo", "__pycache__", ".vscode", ".idea"}
SKIP_FILES = {".cursorrules", ".cursorignore"}


def _frame_xy(tensor: torch.Tensor, frame: int = 32) -> np.ndarray:
    array = tensor.detach().cpu().numpy()
    if array.ndim == 4:
        array = array[..., 0]
    return array[:2, frame, :].T


def plot_skeleton(dataset: AUTSLKeypointDataset) -> None:
    index = 0
    for i, sample in enumerate(dataset.samples):
        if sample[2] == SAMPLE_VIDEOS[3]:
            index = i
            break
    tensor, label, video = dataset[index]
    xy = _frame_xy(tensor, 32)
    edges = build_edge_list()
    fig, ax = plt.subplots(figsize=(10, 8))
    for u, v in edges:
        ax.plot([xy[u, 0], xy[v, 0]], [xy[u, 1], xy[v, 1]], color="#607D8B", lw=1.2, zorder=1)
    colors = []
    for node in range(xy.shape[0]):
        if node < 21:
            colors.append("#1565C0")
        elif node < 42:
            colors.append("#EF6C00")
        elif node < 44:
            colors.append("#2E7D32")
        else:
            colors.append("#C62828")
    ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=36, zorder=2)
    for node, (x_pos, y_pos) in enumerate(xy):
        ax.text(x_pos, y_pos, str(node), fontsize=6, ha="left", va="bottom")
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (omuz genisligi)")
    ax.set_ylabel("y (omuz genisligi)")
    ax.set_title(f"46 dugum, 59 kenar | {video} | t=32 | {dataset.label_to_tr[label]}")
    ax.legend(
        handles=[
            Patch(color="#1565C0", label="Sol el 0-20"),
            Patch(color="#EF6C00", label="Sag el 21-41"),
            Patch(color="#2E7D32", label="Omuz 42-43"),
            Patch(color="#C62828", label="Dirsek 44-45"),
        ],
        loc="best",
        fontsize=8,
    )
    fig.tight_layout()
    save_figure(fig, OUT / "01_iskelet_46_dugum.png")
    plt.close(fig)


def plot_confusion(model: torch.nn.Module, dataset: AUTSLKeypointDataset, loader: DataLoader) -> tuple[list[int], list[int], list[str]]:
    truths: list[int] = []
    preds: list[int] = []
    names: list[str] = []
    model.eval()
    with torch.inference_mode():
        for batch_x, batch_y, batch_names in loader:
            logits = model(batch_x)
            pred = logits.argmax(dim=1).cpu().tolist()
            truths.extend(int(v) for v in batch_y.tolist())
            preds.extend(int(v) for v in pred)
            names.extend(batch_names)
    labels = list(range(30))
    matrix = confusion_matrix(truths, preds, labels=labels)
    tick = [dataset.label_to_tr[i] for i in labels]
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_xticklabels(tick, rotation=90, fontsize=7)
    ax.set_yticklabels(tick, fontsize=7)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(f"Test karmaşiklik matrisi | n={len(truths)}")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(fig, OUT / "02_confusion_matrix.png")
    plt.close(fig)
    return truths, preds, names


def plot_samples(model: torch.nn.Module, dataset: AUTSLKeypointDataset) -> None:
    by_name = {sample[2]: i for i, sample in enumerate(dataset.samples)}
    rows = []
    model.eval()
    for name in SAMPLE_VIDEOS:
        if name not in by_name:
            continue
        tensor, label, video = dataset[by_name[name]]
        clip = tensor.unsqueeze(0)
        with torch.inference_mode():
            for _ in range(5):
                model(clip)
            start = time.perf_counter()
            repeats = 20
            for _ in range(repeats):
                logits = model(clip)
            elapsed_ms = (time.perf_counter() - start) / repeats * 1000.0
            prob = torch.softmax(logits, dim=1)
            conf, pred = prob.max(dim=1)
        rows.append(
            (
                video,
                dataset.label_to_tr[label],
                dataset.label_to_tr[int(pred.item())],
                float(conf.item()) * 100.0,
                elapsed_ms,
                label == int(pred.item()),
            )
        )
    fig, ax = plt.subplots(figsize=(12, 7))
    ypos = np.arange(len(rows))
    colors = ["#2E7D32" if row[5] else "#C62828" for row in rows]
    ax.barh(ypos, [row[3] for row in rows], color=colors)
    ax.set_yticks(ypos)
    ax.set_yticklabels(
        [f"{row[0].replace('_color.mp4', '')} | {row[1]} -> {row[2]} | {row[4]:.2f} ms" for row in rows],
        fontsize=8,
    )
    ax.set_xlabel("Top-1 guven (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Ornek test tahminleri ve CPU cikarim suresi")
    fig.tight_layout()
    save_figure(fig, OUT / "03_ornek_tahmin_ve_hiz.png")
    plt.close(fig)


def plot_terminal_reports() -> None:
    parts = []
    for name in ("stgcn_train_report.md", "eksik_el_karsilastirma.md"):
        path = ROOT / "outputs" / "logs" / name
        parts.append(f"===== {name} =====")
        parts.append(path.read_text(encoding="utf-8").rstrip())
        parts.append("")
    render_terminal_png("\n".join(parts), OUT / "04_terminal_test_raporu.png", title="on calisma test raporlari")


def _dir_brief(path: Path) -> str:
    files = [item for item in path.iterdir() if item.is_file()]
    total = sum(item.stat().st_size for item in files)
    return f"{len(files)} dosya, {total / (1024 * 1024):.1f} MB"


def project_tree_text() -> str:
    lines = ["on_calisma/"]
    checkpoint = ROOT / "outputs" / "checkpoints" / "best_stgcn_v46.pt"
    if checkpoint.is_file():
        lines.append(f"best_stgcn_v46.pt = {checkpoint.stat().st_size / (1024 * 1024):.3f} MB")

    def walk(folder: Path, prefix: str) -> None:
        children = [
            item
            for item in folder.iterdir()
            if item.name not in SKIP_DIRS and item.name not in SKIP_FILES and not item.name.endswith(".pyc")
        ]
        children.sort(key=lambda item: (not item.is_dir(), item.name.lower()))
        for item in children:
            if item.is_dir() and item.name in {"train", "val", "test"} and item.parent.name in {"AUTSL", "keypoints_v46"}:
                lines.append(f"{prefix}{item.name}/  {_dir_brief(item)}")
                continue
            if item.is_dir() and item.name == "AUTSL":
                lines.append(f"{prefix}AUTSL/")
                walk(item, prefix + "    ")
                continue
            if item.is_dir() and item.name == "keypoints_v46":
                lines.append(f"{prefix}keypoints_v46/")
                walk(item, prefix + "    ")
                continue
            if item.is_file() and item.suffix in {".pt", ".pth", ".npy"}:
                lines.append(f"{prefix}{item.name}  {item.stat().st_size / (1024 * 1024):.3f} MB")
                continue
            if item.is_dir():
                if item.name in {"raw", "processed", "checkpoints", "logs", "figures", "src", "scripts", "docs", "outputs", "data"}:
                    lines.append(f"{prefix}{item.name}/")
                    walk(item, prefix + "    ")
                else:
                    lines.append(f"{prefix}{item.name}/")
                continue
            lines.append(f"{prefix}{item.name}")

    walk(ROOT, "    ")
    return "\n".join(lines)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"cikti: {OUT}")
    dataset = AUTSLKeypointDataset("test")
    print(f"test: {len(dataset)}")
    plot_skeleton(dataset)

    model = STGCN_V46(num_classes=30, in_channels=4, dropout=0.3)
    checkpoint = torch.load(ROOT / "outputs" / "checkpoints" / "best_stgcn_v46.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    truths, preds, _names = plot_confusion(model, dataset, loader)
    correct = sum(int(a == b) for a, b in zip(truths, preds))
    print(f"test top1: {correct / len(truths) * 100:.2f}%  n={len(truths)}")
    plot_samples(model, dataset)
    plot_terminal_reports()
    render_terminal_png(project_tree_text(), OUT / "05_proje_klasor_yapisi.png", title="proje agaci")
    for path in sorted(OUT.glob("*.png")):
        print(f"png: {path.name}  {path.stat().st_size / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    _script = Path(__file__)
    _tee = StdoutTee(sys.stdout, ROOT / "outputs" / "logs" / f"{_script.stem}_konsol.txt")
    sys.stdout = _tee
    _code = 1
    try:
        _code = main()
    finally:
        render_terminal_png(_tee.text(), OUT / "terminal_cikti.png", title=_script.name)
        sys.stdout = _tee.stream
        _tee.close()
    input("\n[TAMAMLANDI] Ekran goruntusu alabilirsiniz. Kapatmak icin Enter'a basin...")
    sys.exit(_code)
