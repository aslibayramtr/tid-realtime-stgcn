#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ST-GCN V46 egitimi ve signer-independent test raporu."""

from __future__ import annotations

import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep.dataset import AUTSLKeypointDataset  # noqa: E402
from src.model.stgcn import STGCN_V46  # noqa: E402

SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 50
PATIENCE = 12
LR = 1e-3
WEIGHT_DECAY = 1e-4
NOISE_STD = 0.01
SHIFT_LIMIT = 3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def augment_train_batch(x: torch.Tensor) -> torch.Tensor:
    """Koordinat gurultusu (kanal 0..2) ve ornek basina ±3 kare kaydirma."""
    out = x.clone()
    out[:, 0:3] = out[:, 0:3] + torch.randn_like(out[:, 0:3]) * NOISE_STD
    shifts = torch.randint(-SHIFT_LIMIT, SHIFT_LIMIT + 1, (out.size(0),), device=out.device)
    for index, shift in enumerate(shifts.tolist()):
        if shift:
            out[index] = torch.roll(out[index], shifts=int(shift), dims=1)
    return out


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float, List[dict]]:
    training = optimizer is not None
    model.train(training)
    grad_ctx = torch.enable_grad() if training else torch.inference_mode()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    records: List[dict] = []

    with grad_ctx:
        for batch_x, batch_y, names in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            if training:
                batch_x = augment_train_batch(batch_x)
                optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            if training:
                loss.backward()
                optimizer.step()
            preds = logits.argmax(dim=1)
            total_loss += float(loss.item()) * batch_y.size(0)
            total_correct += int((preds == batch_y).sum().item())
            total_count += int(batch_y.size(0))
            if not training:
                probs = torch.softmax(logits, dim=1)
                confidence, top_index = probs.max(dim=1)
                top5 = probs.topk(min(5, probs.size(1)), dim=1).indices
                for i, name in enumerate(names):
                    records.append(
                        {
                            "video": name,
                            "true": int(batch_y[i].item()),
                            "pred": int(top_index[i].item()),
                            "confidence": float(confidence[i].item()),
                            "top5": top5[i].detach().cpu().tolist(),
                        }
                    )

    mean_loss = total_loss / max(total_count, 1)
    top1 = total_correct / max(total_count, 1)
    return mean_loss, top1, records


def top5_accuracy(records: Sequence[dict]) -> float:
    if not records:
        return 0.0
    hits = sum(1 for row in records if row["true"] in row["top5"])
    return hits / len(records)


def confused_pairs(records: Sequence[dict], label_to_tr: Dict[int, str], limit: int = 5) -> List[Tuple[str, str, int]]:
    counts: Counter[Tuple[int, int]] = Counter()
    for row in records:
        if row["true"] != row["pred"]:
            counts[(row["true"], row["pred"])] += 1
    pairs = []
    for (true_id, pred_id), count in counts.most_common(limit):
        pairs.append((label_to_tr[true_id], label_to_tr[pred_id], count))
    return pairs


def benchmark_cpu(model: nn.Module, sample: torch.Tensor, repeats: int = 50) -> float:
    model = model.to("cpu").eval()
    clip = sample[:1].to("cpu")
    with torch.inference_mode():
        for _ in range(10):
            model(clip)
        start = time.perf_counter()
        for _ in range(repeats):
            model(clip)
        elapsed = time.perf_counter() - start
    return (elapsed / repeats) * 1000.0


def write_report(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"cihaz: {device}")

    train_ds = AUTSLKeypointDataset("train")
    val_ds = AUTSLKeypointDataset("val")
    test_ds = AUTSLKeypointDataset("test")
    print(f"ornek: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = STGCN_V46(num_classes=30, in_channels=4, dropout=0.3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parametre: {n_params}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    ckpt_path = ROOT / "outputs" / "checkpoints" / "best_stgcn_v46.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = -1.0
    best_epoch = 0
    stale = 0
    history: List[str] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_top1, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_top1, _ = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()
        line = (
            f"epoch {epoch:02d}  train_loss={train_loss:.4f}  train_top1={train_top1 * 100:.2f}%  "
            f"val_loss={val_loss:.4f}  val_top1={val_top1 * 100:.2f}%"
        )
        print(line, flush=True)
        history.append(line)
        if val_top1 > best_val:
            best_val = val_top1
            best_epoch = epoch
            stale = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_top1": val_top1}, ckpt_path)
        else:
            stale += 1
            if stale >= PATIENCE:
                print(f"erken durdurma: {PATIENCE} epoch boyunca val Top-1 iyilesmedi")
                break

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    test_loss, test_top1, records = run_epoch(model, test_loader, criterion, device, optimizer=None)
    test_top5 = top5_accuracy(records)
    macro_f1 = f1_score(
        [row["true"] for row in records],
        [row["pred"] for row in records],
        average="macro",
        labels=list(range(30)),
        zero_division=0,
    )
    pairs = confused_pairs(records, test_ds.label_to_tr, limit=5)

    rng = np.random.default_rng(SEED)
    pick_count = min(10, len(records))
    picked = [records[int(i)] for i in rng.choice(len(records), size=pick_count, replace=False)]

    sample = next(iter(test_loader))[0]
    infer_ms = benchmark_cpu(model, sample)
    fps = 1000.0 / infer_ms if infer_ms > 0 else 0.0
    size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    lines = [
        "# ST-GCN V46 Egitim ve Test Raporu",
        "",
        f"- En iyi epoch: {best_epoch}",
        f"- En iyi val Top-1: {best_val * 100:.2f}%",
        f"- Test kaybi: {test_loss:.4f}",
        f"- Test ornek sayisi: {len(records)}",
        "",
        "## Epoch ozeti",
        "",
        *[f"- {row}" for row in history],
        "",
        "## Test metrikleri",
        "",
        f"- Test Top-1 Dogruluk (%): {test_top1 * 100:.2f}",
        f"- Test Top-5 Dogruluk (%): {test_top5 * 100:.2f}",
        f"- Makro F1: {macro_f1:.4f}",
        "",
        "## En cok karisan 5 kelime cifti",
        "",
    ]
    if pairs:
        for true_word, pred_word, count in pairs:
            lines.append(f"- {true_word} -> {pred_word} : {count}")
    else:
        lines.append("- Karisiklik yok")

    lines.extend(
        [
            "",
            "## Rastgele 10 test videosu",
            "",
            "[Video Adı | Gerçek Kelime | Model Tahmini | Güven (%) | Durum (DOĞRU/YANLIŞ)]",
            "",
        ]
    )
    for row in picked:
        true_word = test_ds.label_to_tr[row["true"]]
        pred_word = test_ds.label_to_tr[row["pred"]]
        status = "DOĞRU" if row["true"] == row["pred"] else "YANLIŞ"
        lines.append(
            f"[{row['video']} | {true_word} | {pred_word} | {row['confidence'] * 100:.2f} | {status}]"
        )

    lines.extend(
        [
            "",
            "## Model olculeri",
            "",
            f"- Toplam parametre: {n_params}",
            f"- Disk boyutu (MB): {size_mb:.3f}",
            f"- CPU tek video cikarim (ms): {infer_ms:.3f}",
            f"- CPU video kapasitesi (FPS): {fps:.2f}",
            "",
        ]
    )
    report_path = ROOT / "outputs" / "logs" / "stgcn_train_report.md"
    write_report(report_path, lines)

    print(f"Test Top-1: {test_top1 * 100:.2f}%")
    print(f"Test Top-5: {test_top5 * 100:.2f}%")
    print(f"Makro F1: {macro_f1:.4f}")
    print(f"parametre={n_params}  boyut={size_mb:.3f} MB  cpu={infer_ms:.3f} ms  fps={fps:.2f}")
    print(f"rapor: {report_path}")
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
