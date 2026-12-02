#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V=46 joint verisi uzerinde iki alternatif modelin karsilastirmasi."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep.dataset import AUTSLKeypointDataset  # noqa: E402
from src.model.alt_models import MultiScale_STGCN, SkeletonBiGRU_Attn  # noqa: E402
from src.report.export import StdoutTee, render_terminal_png, save_figure  # noqa: E402

FIG = ROOT / "outputs" / "figures" / "deney_01_alternatif_model"
LOG_MD = ROOT / "outputs" / "logs" / "deney_01_alternatif_model.md"
BASELINE = {
    "name": "STGCN_V46",
    "top1": 68.46,
    "top5": 97.41,
    "f1": 0.6773,
    "params": 252814,
    "mb": 1.027,
    "ms": 4.15,
}


def load_train_module():
    path = Path(__file__).resolve().parent / "03_train_stgcn.py"
    spec = importlib.util.spec_from_file_location("train_stgcn", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def cpu_ms(model: nn.Module, sample: torch.Tensor) -> float:
    model = model.to("cpu").eval()
    clip = sample[:1].to("cpu")
    with torch.inference_mode():
        for _ in range(10):
            model(clip)
        start = time.perf_counter()
        repeats = 50
        for _ in range(repeats):
            model(clip)
        elapsed = time.perf_counter() - start
    return (elapsed / repeats) * 1000.0


def train_one(name: str, model: nn.Module, train_mod, loaders, device) -> dict:
    train_mod.set_seed(train_mod.SEED)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_mod.LR, weight_decay=train_mod.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_mod.MAX_EPOCHS)
    ckpt_path = ROOT / "outputs" / "checkpoints" / f"best_deney01_{name}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = -1.0
    best_epoch = 0
    history = []
    train_loader, val_loader, test_loader = loaders
    for epoch in range(1, train_mod.MAX_EPOCHS + 1):
        train_loss, train_top1, _ = train_mod.run_epoch(model, train_loader, criterion, device, optimizer)
        _val_loss, val_top1, _ = train_mod.run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "train_top1": train_top1, "val_top1": val_top1})
        print(
            f"{name} epoch {epoch:02d}  train_loss={train_loss:.4f}  "
            f"train_top1={train_top1 * 100:.2f}%  val_top1={val_top1 * 100:.2f}%",
            flush=True,
        )
        if val_top1 > best_val:
            best_val = val_top1
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_top1": val_top1, "name": name}, ckpt_path)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    _loss, top1, records = train_mod.run_epoch(model, test_loader, criterion, device, optimizer=None)
    top5 = train_mod.top5_accuracy(records)
    macro_f1 = float(
        f1_score(
            [row["true"] for row in records],
            [row["pred"] for row in records],
            average="macro",
            labels=list(range(30)),
            zero_division=0,
        )
    )
    sample = next(iter(test_loader))[0]
    infer_ms = cpu_ms(model, sample)
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    print(
        f"{name} TEST top1={top1 * 100:.2f}% top5={top5 * 100:.2f}% "
        f"f1={macro_f1:.4f} params={count_params(model)} mb={size_mb:.3f} ms={infer_ms:.2f} "
        f"best_epoch={best_epoch} val={best_val * 100:.2f}%",
        flush=True,
    )
    return {
        "name": name,
        "top1": top1 * 100.0,
        "top5": top5 * 100.0,
        "f1": macro_f1,
        "params": count_params(model),
        "mb": size_mb,
        "ms": infer_ms,
        "best_epoch": best_epoch,
        "best_val": best_val * 100.0,
        "history": history,
        "records": records,
        "ckpt": ckpt_path,
    }


def plot_comparison(rows: list[dict]) -> None:
    labels = [row["name"] for row in rows]
    metrics = ["top1", "top5", "f1"]
    titles = ["Test Top-1 (%)", "Test Top-5 (%)", "Makro F1 x100"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    colors = ["#1565C0", "#EF6C00", "#2E7D32"]
    for ax, key, title in zip(axes[:3], metrics, titles):
        values = [row[key] * (100.0 if key == "f1" else 1.0) for row in rows]
        ax.bar(labels, values, color=colors)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylim(0, 100)
    axes[3].bar(labels, [row["ms"] for row in rows], color=colors)
    axes[3].set_title("CPU (ms)")
    axes[3].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    save_figure(fig, FIG / "01_model_karsilastirma.png")
    plt.close(fig)


def plot_curves(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for result in results:
        epochs = [row["epoch"] for row in result["history"]]
        axes[0].plot(epochs, [row["train_loss"] for row in result["history"]], label=result["name"])
        axes[1].plot(epochs, [row["val_top1"] * 100.0 for row in result["history"]], label=result["name"])
    axes[0].set_title("Egitim kaybi")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_title("Dogrulama Top-1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Top-1 (%)")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    save_figure(fig, FIG / "02_egitim_dogrulama_egrileri.png")
    plt.close(fig)


def plot_confusion(result: dict, label_to_tr: dict) -> None:
    truths = [row["true"] for row in result["records"]]
    preds = [row["pred"] for row in result["records"]]
    matrix = confusion_matrix(truths, preds, labels=list(range(30)))
    ticks = [label_to_tr[i] for i in range(30)]
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(30))
    ax.set_yticks(range(30))
    ax.set_xticklabels(ticks, rotation=90, fontsize=7)
    ax.set_yticklabels(ticks, fontsize=7)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(f"{result['name']} test karmaşiklik matrisi | n={len(truths)}")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(fig, FIG / "03_en_iyi_model_confusion_matrix.png")
    plt.close(fig)


def write_report(rows: list[dict], best_name: str) -> str:
    lines = [
        "# Deney 01 — Alternatif Model Karsilastirmasi",
        "",
        "Veri: mevcut V=46 joint tensörleri. Bone, motion, eksik el ve yüz düğümü eklenmedi.",
        "Bölünme: train 3736 / val 591 / test 501. Seed=42, batch=32, 50 epoch, AdamW lr=1e-3.",
        "Taban çizgi ağırlığı yeniden eğitilmedi; sayılar mevcut ST-GCN test raporundandır.",
        "",
        f"En yüksek test Top-1: **{best_name}**",
        "",
        "| Model | Test Top-1 (%) | Test Top-5 (%) | Makro F1 | Parametre | Boyut (MB) | CPU (ms) | En iyi epoch | Val Top-1 (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        epoch = row.get("best_epoch", "-")
        val = f"{row['best_val']:.2f}" if "best_val" in row else "-"
        lines.append(
            f"| {row['name']} | {row['top1']:.2f} | {row['top5']:.2f} | {row['f1']:.4f} | "
            f"{row['params']} | {row['mb']:.3f} | {row['ms']:.2f} | {epoch} | {val} |"
        )
    lines.append("")
    text = "\n".join(lines)
    LOG_MD.parent.mkdir(parents=True, exist_ok=True)
    LOG_MD.write_text(text, encoding="utf-8")
    print(text, flush=True)
    return text


def main() -> int:
    train_mod = load_train_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"cihaz: {device}", flush=True)
    FIG.mkdir(parents=True, exist_ok=True)
    train_ds = AUTSLKeypointDataset("train")
    val_ds = AUTSLKeypointDataset("val")
    test_ds = AUTSLKeypointDataset("test")
    print(f"ornek: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}", flush=True)
    if (len(train_ds), len(val_ds), len(test_ds)) != (3736, 591, 501):
        raise RuntimeError("Beklenen bolunme 3736/591/501 degil")
    loaders = (
        DataLoader(train_ds, batch_size=train_mod.BATCH_SIZE, shuffle=True, num_workers=0),
        DataLoader(val_ds, batch_size=train_mod.BATCH_SIZE, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=train_mod.BATCH_SIZE, shuffle=False, num_workers=0),
    )
    builders = {
        "SkeletonBiGRU_Attn": SkeletonBiGRU_Attn,
        "MultiScale_STGCN": MultiScale_STGCN,
    }
    trained = []
    for name, builder in builders.items():
        model = builder(num_classes=30, in_channels=4, dropout=0.3)
        print(f"{name} parametre={count_params(model)}", flush=True)
        trained.append(train_one(name, model, train_mod, loaders, device))
    rows = [dict(BASELINE, best_epoch="-", best_val=73.94)]
    rows.extend(trained)
    best = max(trained, key=lambda row: (row["top1"], row["f1"]))
    plot_comparison(rows)
    plot_curves(trained)
    plot_confusion(best, test_ds.label_to_tr)
    summary = write_report(rows, best["name"])
    render_terminal_png(summary, FIG / "terminal_cikti.png", title="deney 01 ozet")
    print(f"en iyi test modeli: {best['name']}  top1={best['top1']:.2f}%", flush=True)
    print(f"rapor: {LOG_MD}", flush=True)
    return 0


if __name__ == "__main__":
    _script = Path(__file__)
    _tee = StdoutTee(sys.stdout, ROOT / "outputs" / "logs" / "deney_01_alternatif_model_konsol.txt")
    sys.stdout = _tee
    _code = 1
    try:
        _code = main()
    finally:
        sys.stdout = _tee.stream
        _tee.close()
    input("\n[TAMAMLANDI] Ekran goruntusu alabilirsiniz. Kapatmak icin Enter'a basin...")
    sys.exit(_code)
