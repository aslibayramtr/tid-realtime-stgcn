#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""J+B+M uzerinde iki eksik el doldurma yonteminin karsilastirmasi."""

from __future__ import annotations

import importlib.util
import subprocess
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
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep.dataset import AUTSLKeypointDataset  # noqa: E402
from src.data_prep.features import JBM_CHANNELS, joint_bone_motion  # noqa: E402
from src.model.alt_models import SkeletonBiGRU_Attn  # noqa: E402
from src.report.export import StdoutTee, render_terminal_png, save_figure  # noqa: E402

FIG = ROOT / "outputs" / "figures" / "deney_03_eksik_el_karar"
LOG_MD = ROOT / "outputs" / "logs" / "deney_03_eksik_el_karar.md"
CKPT = ROOT / "outputs" / "checkpoints" / "best_deney03_bigru_jbm_eksikel.pt"
HANDS = (("left", slice(0, 21), 1.0), ("right", slice(21, 42), -1.0))
ZERO = 1e-6
LONG_GAP = 12
BLEND = 6.0
MISSING_VIDEO = 0.20
BASE = {
    "name": "Adim 2 J+B+M (0,0,0)",
    "top1": 91.42,
    "top5": 99.40,
    "f1": 0.9145,
    "params": 220190,
    "mb": 0.847,
    "ms": 2.94,
    "err_missing": 12.78,
    "err_other": 7.07,
}


def load_train_module():
    path = Path(__file__).resolve().parent / "03_train_stgcn.py"
    spec = importlib.util.spec_from_file_location("train_stgcn", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rest_hand(sign: float) -> np.ndarray:
    """Bel hizasinda, omuz genisligi biriminde gevsek el. sign: sol +1, sag -1."""
    points = np.zeros((21, 3), dtype=np.float32)
    wrist = np.array([0.48 * sign, 1.15, 0.02], dtype=np.float32)
    points[0] = wrist
    chains = (
        (1, 2, 3, 4, 0.00),
        (5, 6, 7, 8, 0.05),
        (9, 10, 11, 12, 0.09),
        (13, 14, 15, 16, 0.13),
        (17, 18, 19, 20, 0.17),
    )
    step = np.array([0.012 * sign, 0.055, 0.0], dtype=np.float32)
    for a, b, c, d, offset in chains:
        base = wrist + np.array([offset * sign, 0.04, 0.0], dtype=np.float32)
        points[a] = base
        points[b] = base + step
        points[c] = base + 2.0 * step
        points[d] = base + 3.0 * step
    return points


REST = tuple((hand, sign, _rest_hand(sign)) for _name, hand, sign in HANDS)


def missing_mask(xyz: np.ndarray, hand: slice) -> np.ndarray:
    return np.all(np.abs(xyz[:, :, hand]) < ZERO, axis=(0, 2))


def missing_video(joint: np.ndarray) -> bool:
    xyz = joint[:3]
    for _name, hand, _sign in HANDS:
        if float(missing_mask(xyz, hand).mean()) > MISSING_VIDEO:
            return True
    return False


def _fill_hand(hand: np.ndarray, missing: np.ndarray, rest: np.ndarray, method: str) -> np.ndarray:
    out = hand.copy()
    if method == "A":
        out[missing] = rest
        return out
    valid = np.flatnonzero(~missing)
    if valid.size == 0:
        out[:] = rest
        return out
    for frame in np.flatnonzero(missing):
        prev = valid[valid < frame]
        nxt = valid[valid > frame]
        if prev.size and nxt.size:
            left, right = int(prev[-1]), int(nxt[0])
            alpha = (frame - left) / (right - left)
            interp = (1.0 - alpha) * out[left] + alpha * out[right]
            gap = right - left - 1
            if gap <= LONG_GAP:
                out[frame] = interp
            else:
                weight = min(min(frame - left, right - frame) / BLEND, 1.0)
                out[frame] = (1.0 - weight) * interp + weight * rest
        elif prev.size:
            left = int(prev[-1])
            weight = min((frame - left) / BLEND, 1.0)
            out[frame] = (1.0 - weight) * out[left] + weight * rest
        else:
            right = int(nxt[0])
            weight = min((right - frame) / BLEND, 1.0)
            out[frame] = (1.0 - weight) * out[right] + weight * rest
    return out


def repair_joint(joint: np.ndarray, method: str) -> np.ndarray:
    """Bone/motion oncesinde eksik eli doldurur. Girdi kopyalanir."""
    array = np.array(joint, dtype=np.float32, copy=True)
    if array.ndim == 4 and array.shape[-1] == 1:
        array = array[..., 0]
    xyz = array[:3]
    for hand, _sign, rest in REST:
        missing = missing_mask(xyz, hand)
        if not missing.any():
            continue
        block = np.transpose(xyz[:, :, hand], (1, 2, 0))
        filled = _fill_hand(block, missing, rest, method)
        xyz[:, :, hand] = np.transpose(filled, (2, 0, 1))
    return array


class RepairedJBM(Dataset):
    def __init__(self, split: str, method: str) -> None:
        self.base = AUTSLKeypointDataset(split)
        self.method = method

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        tensor, label, name = self.base[index]
        repaired = repair_joint(tensor.numpy(), self.method)
        features = joint_bone_motion(repaired)
        return torch.from_numpy(features), label, name


def count_params(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def cpu_ms(model: nn.Module, sample: torch.Tensor) -> float:
    model = model.to("cpu").eval()
    clip = sample[:1].cpu()
    with torch.inference_mode():
        for _ in range(10):
            model(clip)
        start = time.perf_counter()
        for _ in range(50):
            model(clip)
        elapsed = time.perf_counter() - start
    return elapsed / 50.0 * 1000.0


def error_rates(records: list[dict], missing_names: set[str]) -> tuple[float, float, int]:
    low = [row for row in records if row["video"] in missing_names]
    rest = [row for row in records if row["video"] not in missing_names]

    def rate(rows: list[dict]) -> float:
        if not rows:
            return 0.0
        wrong = sum(row["true"] != row["pred"] for row in rows)
        return 100.0 * wrong / len(rows)

    return rate(low), rate(rest), len(low)


def train_method(name: str, method: str, train_mod, device) -> dict:
    train_mod.set_seed(train_mod.SEED)
    train_ds = RepairedJBM("train", method)
    val_ds = RepairedJBM("val", method)
    test_ds = RepairedJBM("test", method)
    print(f"{name} ornek train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}", flush=True)
    if (len(train_ds), len(val_ds), len(test_ds)) != (3736, 591, 501):
        raise RuntimeError("Beklenen bolunme 3736/591/501 degil")
    loaders = (
        DataLoader(train_ds, batch_size=train_mod.BATCH_SIZE, shuffle=True, num_workers=0),
        DataLoader(val_ds, batch_size=train_mod.BATCH_SIZE, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=train_mod.BATCH_SIZE, shuffle=False, num_workers=0),
    )
    model = SkeletonBiGRU_Attn(num_classes=30, in_channels=JBM_CHANNELS, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_mod.LR, weight_decay=train_mod.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_mod.MAX_EPOCHS)
    best_val = -1.0
    best_epoch = 0
    best_state = None
    history = []
    for epoch in range(1, train_mod.MAX_EPOCHS + 1):
        train_loss, train_top1, _ = train_mod.run_epoch(model, loaders[0], criterion, device, optimizer)
        _val_loss, val_top1, _ = train_mod.run_epoch(model, loaders[1], criterion, device, optimizer=None)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_top1": val_top1, "name": name})
        print(
            f"{name} epoch {epoch:02d}  loss={train_loss:.4f}  train={train_top1 * 100:.2f}%  val={val_top1 * 100:.2f}%",
            flush=True,
        )
        if val_top1 > best_val:
            best_val = val_top1
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to(device)
    _loss, top1, records = train_mod.run_epoch(model, loaders[2], criterion, device, optimizer=None)
    top5 = train_mod.top5_accuracy(records)
    macro = float(
        f1_score(
            [row["true"] for row in records],
            [row["pred"] for row in records],
            average="macro",
            labels=list(range(30)),
            zero_division=0,
        )
    )
    return {
        "name": name,
        "method": method,
        "top1": top1 * 100.0,
        "top5": top5 * 100.0,
        "f1": macro,
        "params": count_params(model),
        "ms": cpu_ms(model, next(iter(loaders[2]))[0]),
        "best_epoch": best_epoch,
        "best_val": best_val * 100.0,
        "history": history,
        "records": records,
        "state": best_state,
        "label_to_tr": test_ds.base.label_to_tr,
    }


def plot_compare(results: list[dict]) -> None:
    labels = ["Adim 2 sifir", "Yontem A bel", "Yontem B ara"]
    rows = [BASE] + results
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    colors = ["#6A1B9A", "#1565C0", "#2E7D32"]
    axes[0].bar(labels, [row["top1"] for row in rows], color=colors)
    axes[0].set_ylim(80, 100)
    axes[0].set_title("Genel Test Top-1 (%)")
    axes[1].bar(labels, [row["err_missing"] for row in rows], color=colors)
    axes[1].set_title("Kayip elli video hata orani (%)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    save_figure(fig, FIG / "01_eksik_el_yontem_karsilastirma.png")
    plt.close(fig)


def plot_curves(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for result in results:
        epochs = [row["epoch"] for row in result["history"]]
        axes[0].plot(epochs, [row["train_loss"] for row in result["history"]], label=result["name"])
        axes[1].plot(epochs, [row["val_top1"] * 100.0 for row in result["history"]], label=result["name"])
    axes[0].set_title("Egitim kaybi")
    axes[0].set_xlabel("Epoch")
    axes[1].set_title("Dogrulama Top-1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Top-1 (%)")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    save_figure(fig, FIG / "02_egitim_dogrulama_egrileri.png")
    plt.close(fig)


def plot_confusion(result: dict) -> None:
    truths = [row["true"] for row in result["records"]]
    preds = [row["pred"] for row in result["records"]]
    matrix = confusion_matrix(truths, preds, labels=list(range(30)))
    ticks = [result["label_to_tr"][i] for i in range(30)]
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(matrix, cmap="Greens")
    ax.set_xticks(range(30))
    ax.set_yticks(range(30))
    ax.set_xticklabels(ticks, rotation=90, fontsize=7)
    ax.set_yticklabels(ticks, fontsize=7)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(f"{result['name']} | n={len(truths)}")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(fig, FIG / "03_confusion_matrix_eksik_el.png")
    plt.close(fig)


def write_report(results: list[dict], winner: dict, missing_count: int) -> str:
    lines = [
        "# Deney 03 — Eksik El Cozum Karari",
        "",
        "Model: SkeletonBiGRU_Attn. Akis: doldurma sonrasi Joint + Bone + Motion.",
        "Doldurma, T=64 olarak kaydedilmis eklem dizisinde ve bone/motion hesabindan once yapilir.",
        "Eksik kare: elin 21 dugumunun xyz degeri sifir. Guven kanali el dugumlerinde zaten sifirdir.",
        f"Kayip elli video: karelerin %{MISSING_VIDEO * 100:.0f} inden fazlasinda el sifir. Bu kumede {missing_count} test videosu var.",
        "Seed=42, batch=32, 50 epoch. Diskteki npy ve onceki agirliklara yazilmaz.",
        "",
        "| Yontem | Top-1 (%) | Top-5 (%) | Makro F1 | Parametre | Boyut (MB) | CPU (ms) | Kayip el hata (%) | Diger hata (%) | Epoch | Val Top-1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {BASE['name']} | {BASE['top1']:.2f} | {BASE['top5']:.2f} | {BASE['f1']:.4f} | {BASE['params']} | {BASE['mb']:.3f} | {BASE['ms']:.2f} | {BASE['err_missing']:.2f} | {BASE['err_other']:.2f} | 23 | 96.11 |",
    ]
    for row in results:
        lines.append(
            f"| {row['name']} | {row['top1']:.2f} | {row['top5']:.2f} | {row['f1']:.4f} | {row['params']} | "
            f"{row['mb']:.3f} | {row['ms']:.2f} | {row['err_missing']:.2f} | {row['err_other']:.2f} | "
            f"{row['best_epoch']} | {row['best_val']:.2f} |"
        )
    lines.extend(
        [
            "",
            f"Kaydedilen agirlik: {winner['name']} (daha yuksek val Top-1).",
            f"Kayip elli hata, Adim 2'ye gore: {winner['err_missing'] - BASE['err_missing']:+.2f} puan.",
            "",
        ]
    )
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
    raw_test = AUTSLKeypointDataset("test")
    missing_names = set()
    for index in range(len(raw_test)):
        tensor, _label, name = raw_test[index]
        if missing_video(tensor.numpy()):
            missing_names.add(name)
    print(f"kayip elli test videosu: {len(missing_names)}", flush=True)
    results = []
    for method, title in (("A", "Yontem A bel hizasi"), ("B", "Yontem B ara hareket")):
        result = train_method(title, method, train_mod, device)
        err_low, err_rest, count = error_rates(result["records"], missing_names)
        result["err_missing"] = err_low
        result["err_other"] = err_rest
        result["missing_count"] = count
        print(
            f"{title} TEST top1={result['top1']:.2f}% top5={result['top5']:.2f}% f1={result['f1']:.4f} "
            f"kayip_hata={err_low:.2f}% diger={err_rest:.2f}% ms={result['ms']:.2f}",
            flush=True,
        )
        results.append(result)
    winner = max(results, key=lambda row: (row["best_val"], row["top1"]))
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": winner["state"], "epoch": winner["best_epoch"], "val_top1": winner["best_val"] / 100.0, "name": winner["name"]},
        CKPT,
    )
    winner["mb"] = CKPT.stat().st_size / (1024 * 1024)
    for result in results:
        if result is not winner:
            result["mb"] = sum(tensor.numel() * tensor.element_size() for tensor in result["state"].values()) / (1024 * 1024)
    plot_compare(results)
    plot_curves(results)
    plot_confusion(winner)
    summary = write_report(results, winner, len(missing_names))
    render_terminal_png(summary, FIG / "terminal_cikti.png", title="deney 03 ozet")
    open_summary_window()
    return 0


if __name__ == "__main__":
    _tee = StdoutTee(sys.stdout, ROOT / "outputs" / "logs" / "deney_03_eksik_el_karar_konsol.txt")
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
