#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sifir maskeleme ile zamansal enterpolasyonun test metriklerini karsilastirir."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep.dataset import AUTSLKeypointDataset  # noqa: E402
from src.model.stgcn import STGCN_V46  # noqa: E402


def load_train_module():
    path = Path(__file__).resolve().parent / "03_train_stgcn.py"
    spec = importlib.util.spec_from_file_location("train_stgcn", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_baseline(report_path: Path) -> dict[str, float]:
    text = report_path.read_text(encoding="utf-8")
    patterns = {
        "top1": r"Test Top-1 Dogruluk \(%\):\s*([0-9]+(?:\.[0-9]+)?)",
        "top5": r"Test Top-5 Dogruluk \(%\):\s*([0-9]+(?:\.[0-9]+)?)",
        "f1": r"Makro F1:\s*([0-9]+(?:\.[0-9]+)?)",
    }
    values: dict[str, float] = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match is None:
            raise ValueError(f"Raporda '{key}' bulunamadi: {report_path}")
        values[key] = float(match.group(1))
    return values


def signed(delta: float, digits: int = 2) -> str:
    return f"{delta:+.{digits}f}"


def main() -> int:
    train = load_train_module()
    train.set_seed(train.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"cihaz: {device}")
    print("ayar: interpolate_missing=True")

    train_ds = AUTSLKeypointDataset("train", interpolate_missing=True)
    val_ds = AUTSLKeypointDataset("val", interpolate_missing=True)
    test_ds = AUTSLKeypointDataset("test", interpolate_missing=True)
    print(f"ornek: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=train.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=train.BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=train.BATCH_SIZE, shuffle=False, num_workers=0)

    model = STGCN_V46(num_classes=30, in_channels=4, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train.LR, weight_decay=train.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train.MAX_EPOCHS)

    ckpt_path = ROOT / "outputs" / "checkpoints" / "best_stgcn_v46_interp.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = -1.0
    best_epoch = 0
    stale = 0
    for epoch in range(1, train.MAX_EPOCHS + 1):
        train_loss, train_top1, _ = train.run_epoch(model, train_loader, criterion, device, optimizer)
        _val_loss, val_top1, _ = train.run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()
        print(
            f"epoch {epoch:02d}  train_loss={train_loss:.4f}  train_top1={train_top1 * 100:.2f}%  "
            f"val_top1={val_top1 * 100:.2f}%",
            flush=True,
        )
        if val_top1 > best_val:
            best_val = val_top1
            best_epoch = epoch
            stale = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_top1": val_top1}, ckpt_path)
        else:
            stale += 1
            if stale >= train.PATIENCE:
                print(f"erken durdurma: {train.PATIENCE} epoch boyunca val Top-1 iyilesmedi")
                break

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    _test_loss, test_top1, records = train.run_epoch(model, test_loader, criterion, device, optimizer=None)
    test_top5 = train.top5_accuracy(records)
    macro_f1 = float(
        f1_score(
            [row["true"] for row in records],
            [row["pred"] for row in records],
            average="macro",
            labels=list(range(30)),
            zero_division=0,
        )
    )

    baseline_path = ROOT / "outputs" / "logs" / "stgcn_train_report.md"
    baseline = read_baseline(baseline_path)
    interp = {
        "top1": test_top1 * 100.0,
        "top5": test_top5 * 100.0,
        "f1": macro_f1,
    }
    delta_top1 = round(interp["top1"], 2) - round(baseline["top1"], 2)
    delta_top5 = round(interp["top5"], 2) - round(baseline["top5"], 2)
    delta_f1 = round(interp["f1"], 4) - round(baseline["f1"], 4)

    report_path = ROOT / "outputs" / "logs" / "eksik_el_karsilastirma.md"
    lines = [
        "# Eksik El Karsilastirmasi",
        "",
        f"- Enterpolasyon en iyi epoch: {best_epoch}",
        f"- Enterpolasyon en iyi val Top-1: {best_val * 100:.2f}%",
        f"- Test ornek sayisi: {len(records)}",
        "",
        "| Metrik | Sıfır Maskeleme (interpolate_missing=False) | Zamansal Enterpolasyon (interpolate_missing=True) | Fark |",
        "|---|---:|---:|---:|",
        f"| Test Top-1 (%) | {baseline['top1']:.2f} | {interp['top1']:.2f} | {signed(delta_top1)} puan |",
        f"| Test Top-5 (%) | {baseline['top5']:.2f} | {interp['top5']:.2f} | {signed(delta_top5)} puan |",
        f"| Makro F1 | {baseline['f1']:.4f} | {interp['f1']:.4f} | {signed(delta_f1, 4)} |",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Test Top-1: {interp['top1']:.2f}%  ({signed(delta_top1)} puan)")
    print(f"Test Top-5: {interp['top5']:.2f}%  ({signed(delta_top5)} puan)")
    print(f"Makro F1: {interp['f1']:.4f}  ({signed(delta_f1, 4)}, {signed(delta_f1 * 100)} puan)")
    print(f"karsilastirma: {report_path}")
    return 0


if __name__ == "__main__":
    from src.report.export import StdoutTee, figure_dir, render_terminal_png, save_open_figures

    _script = Path(__file__)
    _tee = StdoutTee(sys.stdout, ROOT / "outputs" / "logs" / f"{_script.stem}_konsol.txt")
    sys.stdout = _tee
    _code = 1
    try:
        _code = main()
    finally:
        _folder = figure_dir(_script, ROOT)
        save_open_figures(_folder)
        render_terminal_png(_tee.text(), _folder / "terminal_cikti.png", title=_script.name)
        sys.stdout = _tee.stream
        _tee.close()
    input("\n[TAMAMLANDI] Kapatmak icin Enter'a basin...")
    sys.exit(_code)
