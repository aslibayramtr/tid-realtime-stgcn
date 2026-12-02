#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SkeletonBiGRU_Attn icin Joint+Bone+Motion deneyi."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep.dataset import AUTSLKeypointDataset  # noqa: E402
from src.data_prep.features import JBM_CHANNELS, joint_bone_motion  # noqa: E402
from src.model.alt_models import SkeletonBiGRU_Attn  # noqa: E402
from src.report.export import StdoutTee, render_terminal_png, save_figure  # noqa: E402

FIG = ROOT / "outputs" / "figures" / "deney_02_bone_motion"
LOG_MD = ROOT / "outputs" / "logs" / "deney_02_bone_motion.md"
CKPT = ROOT / "outputs" / "checkpoints" / "best_deney02_bigru_jbm.pt"
JOINT_CKPT = ROOT / "outputs" / "checkpoints" / "best_deney01_SkeletonBiGRU_Attn.pt"
HAND_CONF = 0.20
FOCUS_PAIRS = (
    ("gormek", "bakmak"),
    ("evet", "hoscakal"),
    ("okul", "yemek"),
    ("yarin", "nasil"),
    ("cay", "ev"),
)
PRIOR = [
    {"name": "STGCN_V46 (Sadece Joint)", "top1": 68.46, "top5": 97.41, "f1": 0.6773, "params": 252814, "mb": 1.027, "ms": 4.15},
    {"name": "SkeletonBiGRU_Attn (Sadece Joint)", "top1": 88.02, "top5": 99.20, "f1": 0.8810, "params": 184862, "mb": 0.713, "ms": 2.74},
]


def load_train_module():
    path = Path(__file__).resolve().parent / "03_train_stgcn.py"
    spec = importlib.util.spec_from_file_location("train_stgcn", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class JBMDataset(Dataset):
    def __init__(self, split: str) -> None:
        self.base = AUTSLKeypointDataset(split)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        tensor, label, name = self.base[index]
        features = joint_bone_motion(tensor.numpy())
        return torch.from_numpy(features), label, name


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def cpu_ms(model: nn.Module, sample: torch.Tensor) -> float:
    import time

    model = model.to("cpu").eval()
    clip = sample[:1].cpu()
    with torch.inference_mode():
        for _ in range(10):
            model(clip)
        start = time.perf_counter()
        repeats = 50
        for _ in range(repeats):
            model(clip)
        elapsed = time.perf_counter() - start
    return (elapsed / repeats) * 1000.0


def low_hand_mask(dataset: AUTSLKeypointDataset) -> dict[str, bool]:
    """El koordinatlari sifir olan kare orani yuksek videolar. Guven kanali bu ayrimi vermez."""
    flags = {}
    for index in range(len(dataset)):
        tensor, _label, name = dataset[index]
        xyz = tensor[:3].numpy()
        left = np.all(np.abs(xyz[:, :, 0:21]) < 1e-6, axis=(0, 2))
        right = np.all(np.abs(xyz[:, :, 21:42]) < 1e-6, axis=(0, 2))
        flags[name] = bool(left.mean() > HAND_CONF or right.mean() > HAND_CONF)
    return flags


def predict_joint(dataset: AUTSLKeypointDataset, device: torch.device) -> dict[str, dict]:
    model = SkeletonBiGRU_Attn(num_classes=30, in_channels=4, dropout=0.3)
    checkpoint = torch.load(JOINT_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    out = {}
    with torch.inference_mode():
        for batch_x, batch_y, names in loader:
            logits = model(batch_x.to(device))
            pred = logits.argmax(dim=1).cpu()
            for i, name in enumerate(names):
                out[name] = {"true": int(batch_y[i]), "pred": int(pred[i])}
    return out


def pair_counts(rows: list[dict], label_to_tr: dict[int, str]) -> Counter:
    counts: Counter = Counter()
    for row in rows:
        if row["true"] != row["pred"]:
            counts[(label_to_tr[row["true"]], label_to_tr[row["pred"]])] += 1
    return counts


def train_and_eval(train_mod, device) -> tuple[dict, dict[str, bool], dict[int, str]]:
    train_mod.set_seed(train_mod.SEED)
    train_ds = JBMDataset("train")
    val_ds = JBMDataset("val")
    test_base = AUTSLKeypointDataset("test")
    test_ds = JBMDataset("test")
    print(f"ornek: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} kanal={JBM_CHANNELS}", flush=True)
    if (len(train_ds), len(val_ds), len(test_ds)) != (3736, 591, 501):
        raise RuntimeError("Beklenen bolunme 3736/591/501 degil")
    loaders = (
        DataLoader(train_ds, batch_size=train_mod.BATCH_SIZE, shuffle=True, num_workers=0),
        DataLoader(val_ds, batch_size=train_mod.BATCH_SIZE, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=train_mod.BATCH_SIZE, shuffle=False, num_workers=0),
    )
    model = SkeletonBiGRU_Attn(num_classes=30, in_channels=JBM_CHANNELS, dropout=0.3).to(device)
    print(f"parametre={count_params(model)}", flush=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_mod.LR, weight_decay=train_mod.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_mod.MAX_EPOCHS)
    best_val = -1.0
    best_epoch = 0
    history = []
    for epoch in range(1, train_mod.MAX_EPOCHS + 1):
        train_loss, train_top1, _ = train_mod.run_epoch(model, loaders[0], criterion, device, optimizer)
        _val_loss, val_top1, _ = train_mod.run_epoch(model, loaders[1], criterion, device, optimizer=None)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_top1": val_top1})
        print(
            f"epoch {epoch:02d}  train_loss={train_loss:.4f}  train_top1={train_top1 * 100:.2f}%  val_top1={val_top1 * 100:.2f}%",
            flush=True,
        )
        if val_top1 > best_val:
            best_val = val_top1
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_top1": val_top1}, CKPT)
    checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    _loss, top1, records = train_mod.run_epoch(model, loaders[2], criterion, device, optimizer=None)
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
    sample = next(iter(loaders[2]))[0]
    infer_ms = cpu_ms(model, sample)
    result = {
        "name": "SkeletonBiGRU_Attn (Joint+Bone+Motion)",
        "top1": top1 * 100.0,
        "top5": top5 * 100.0,
        "f1": macro_f1,
        "params": count_params(model),
        "mb": CKPT.stat().st_size / (1024 * 1024),
        "ms": infer_ms,
        "best_epoch": best_epoch,
        "best_val": best_val * 100.0,
        "history": history,
        "records": records,
    }
    print(
        f"TEST top1={result['top1']:.2f}% top5={result['top5']:.2f}% f1={result['f1']:.4f} "
        f"ms={result['ms']:.2f} epoch={best_epoch} val={result['best_val']:.2f}%",
        flush=True,
    )
    hand_flags = low_hand_mask(test_base)
    joint_pred = predict_joint(test_base, device)
    return result, hand_flags, test_ds.base.label_to_tr, joint_pred


def plot_bars(result: dict) -> None:
    rows = PRIOR + [result]
    labels = ["STGCN Joint", "BiGRU Joint", "BiGRU J+B+M"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    colors = ["#1565C0", "#EF6C00", "#6A1B9A"]
    series = [
        ("top1", "Test Top-1 (%)", 100),
        ("top5", "Test Top-5 (%)", 100),
        ("f1", "Makro F1 x100", 100),
        ("ms", "CPU (ms)", None),
    ]
    for ax, (key, title, limit) in zip(axes, series):
        values = [row[key] * (100.0 if key == "f1" else 1.0) for row in rows]
        ax.bar(labels, values, color=colors)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=15)
        if limit:
            ax.set_ylim(0, limit)
    fig.tight_layout()
    save_figure(fig, FIG / "01_joint_vs_jbm_karsilastirma.png")
    plt.close(fig)


def plot_curves(history: list[dict]) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], color="#6A1B9A")
    axes[0].set_title("Egitim kaybi")
    axes[0].set_xlabel("Epoch")
    axes[1].plot(epochs, [row["val_top1"] * 100.0 for row in history], color="#6A1B9A")
    axes[1].set_title("Dogrulama Top-1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Top-1 (%)")
    fig.tight_layout()
    save_figure(fig, FIG / "02_egitim_dogrulama_egrileri.png")
    plt.close(fig)


def plot_confusion(records: list[dict], label_to_tr: dict[int, str]) -> None:
    truths = [row["true"] for row in records]
    preds = [row["pred"] for row in records]
    matrix = confusion_matrix(truths, preds, labels=list(range(30)))
    ticks = [label_to_tr[i] for i in range(30)]
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(matrix, cmap="Purples")
    ax.set_xticks(range(30))
    ax.set_yticks(range(30))
    ax.set_xticklabels(ticks, rotation=90, fontsize=7)
    ax.set_yticklabels(ticks, fontsize=7)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(f"J+B+M test karmaşiklik matrisi | n={len(truths)}")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(fig, FIG / "03_confusion_matrix_jbm.png")
    plt.close(fig)


def error_section(records, joint_pred, hand_flags, label_to_tr) -> list[str]:
    jbm_counts = pair_counts(records, label_to_tr)
    joint_rows = [{"true": row["true"], "pred": joint_pred[row["video"]]["pred"]} for row in records]
    joint_counts = pair_counts(joint_rows, label_to_tr)
    lines = [
        "## Sinif karisikligi degisimi",
        "",
        "Deney 1 Joint modeli salt okunur yuklendi. Eksik el maskesine dokunulmadi.",
        "",
        "| Gercek -> Tahmin | Joint adet | J+B+M adet | Fark |",
        "|---|---:|---:|---:|",
    ]
    shown = set()
    for pair in FOCUS_PAIRS:
        joint_n = joint_counts.get(pair, 0)
        jbm_n = jbm_counts.get(pair, 0)
        lines.append(f"| {pair[0]} -> {pair[1]} | {joint_n} | {jbm_n} | {jbm_n - joint_n:+d} |")
        shown.add(pair)
    for pair, _count in jbm_counts.most_common(8):
        if pair in shown:
            continue
        lines.append(
            f"| {pair[0]} -> {pair[1]} | {joint_counts.get(pair, 0)} | {jbm_counts[pair]} | {jbm_counts[pair] - joint_counts.get(pair, 0):+d} |"
        )
    low = [row for row in records if hand_flags.get(row["video"], False)]
    rest = [row for row in records if not hand_flags.get(row["video"], False)]

    def rate(rows, pred_of):
        if not rows:
            return 0.0
        wrong = 0
        for row in rows:
            pred = pred_of(row)
            if pred != row["true"]:
                wrong += 1
        return 100.0 * wrong / len(rows)

    lines.extend(
        [
            "",
            "## Sifir el koordinati iceren test videolari",
            "",
            f"Sol veya sag elin karelerinin %{HAND_CONF * 100:.0f} inden fazlasinda xyz sifir olan video: {len(low)} / {len(records)}.",
            "Kayitli guven kanali el dugumlerinde sifir oldugu icin ayrim koordinat maskesinden yapildi. Maskeleme kurali degistirilmedi.",
            "",
            f"- Sifir el koordinati hata orani: Joint %{rate(low, lambda row: joint_pred[row['video']]['pred']):.2f}, J+B+M %{rate(low, lambda row: row['pred']):.2f}",
            f"- Diger videolar hata orani: Joint %{rate(rest, lambda row: joint_pred[row['video']]['pred']):.2f}, J+B+M %{rate(rest, lambda row: row['pred']):.2f}",
            "",
        ]
    )
    return lines


def write_report(result, extra: list[str]) -> str:
    rows = PRIOR + [result]
    lines = [
        "# Deney 02 — Bone ve Motion Akislari",
        "",
        "Model: SkeletonBiGRU_Attn. Girdi: Joint (4) + Bone (3) + Motion (3) = 10 kanal.",
        "Bone ve motion diskteki .npy dosyalarina yazilmaz; her ornek okunurken hesaplanir.",
        "Eksik el maskesi bu adimda degistirilmedi. Seed=42, batch=32, 50 epoch.",
        "",
        "| Model | Test Top-1 (%) | Test Top-5 (%) | Makro F1 | Parametre | Boyut (MB) | CPU (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['top1']:.2f} | {row['top5']:.2f} | {row['f1']:.4f} | {row['params']} | {row['mb']:.3f} | {row['ms']:.2f} |"
        )
    lines.extend(
        [
            "",
            f"J+B+M en iyi epoch: {result['best_epoch']} (val Top-1 %{result['best_val']:.2f}).",
            f"Joint Deney 1 Top-1 farki: {result['top1'] - 88.02:+.2f} puan.",
            "",
        ]
    )
    lines.extend(extra)
    text = "\n".join(lines)
    LOG_MD.parent.mkdir(parents=True, exist_ok=True)
    LOG_MD.write_text(text, encoding="utf-8")
    print(text, flush=True)
    return text


def open_summary_window() -> None:
    command = (
        "chcp 65001>nul & "
        f"type \"{LOG_MD}\" & echo. & "
        "echo [TAMAMLANDI] Ekran goruntusu alabilirsiniz. Kapatmak icin Enter'a basin... & "
        "set /p DUMMY="
    )
    subprocess.Popen(["cmd", "/k", command], cwd=str(ROOT), creationflags=subprocess.CREATE_NEW_CONSOLE)


def main() -> int:
    train_mod = load_train_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"cihaz: {device}", flush=True)
    FIG.mkdir(parents=True, exist_ok=True)
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    result, hand_flags, label_to_tr, joint_pred = train_and_eval(train_mod, device)
    plot_bars(result)
    plot_curves(result["history"])
    plot_confusion(result["records"], label_to_tr)
    summary = write_report(result, error_section(result["records"], joint_pred, hand_flags, label_to_tr))
    render_terminal_png(summary, FIG / "terminal_cikti.png", title="deney 02 ozet")
    open_summary_window()
    return 0


if __name__ == "__main__":
    _tee = StdoutTee(sys.stdout, ROOT / "outputs" / "logs" / "deney_02_bone_motion_konsol.txt")
    sys.stdout = _tee
    _code = 1
    try:
        _code = main()
    finally:
        sys.stdout = _tee.stream
        _tee.close()
    try:
        input("\n[TAMAMLANDI] Ekran goruntusu alabilirsiniz. Kapatmak icin Enter'a basin...")
    except EOFError:
        pass
    sys.exit(_code)
