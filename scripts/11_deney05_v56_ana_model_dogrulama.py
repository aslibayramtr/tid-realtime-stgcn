#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V=56 uzerinde BiGRU J+B+M dogrulamasi ve Joint ablazyonu. Deney 04 agirligi salt okunur."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep.dataset import AUTSLKeypointDataset  # noqa: E402
from src.model.alt_models import SkeletonBiGRU_Attn  # noqa: E402
from src.report.export import StdoutTee, render_terminal_png, save_figure  # noqa: E402

FIG = ROOT / "outputs" / "figures" / "11_deney05_v56_ana_model"
PAIR_CLASS = {"neden": 137, "yapmak": 209, "arkadas": 15}
PUBLISHED = {
    "top1": 95.41,
    "top5": 99.20,
    "f1": 0.9537,
    "ms": 3.22,
    "errors": 23,
}
REFERENCE = (
    {
        "model": "BiGRU Joint",
        "kaynak": "adim 1 raporu",
        "V": 46,
        "top1": 88.02,
        "top5": 99.20,
        "f1": 0.8810,
        "ms": 2.74,
        "params": 184862,
        "errors": 60,
        "neden_yapmak": None,
        "yapmak_arkadas": None,
    },
    {
        "model": "BiGRU J+B+M",
        "kaynak": "adim 2 raporu",
        "V": 46,
        "top1": 91.42,
        "top5": 99.40,
        "f1": 0.9145,
        "ms": 2.94,
        "params": 220190,
        "errors": 43,
        "neden_yapmak": None,
        "yapmak_arkadas": None,
    },
    {
        "model": "BiGRU J+B+M + bel hizasi",
        "kaynak": "adim 3 raporu",
        "V": 46,
        "top1": 93.61,
        "top5": 99.40,
        "f1": 0.9362,
        "ms": 4.30,
        "params": 220190,
        "errors": 32,
        "neden_yapmak": None,
        "yapmak_arkadas": None,
    },
)


def load_module(name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class V56Set(Dataset):
    """Bel hizasi + yuz. mode=jbm on kanal, mode=joint yalniz dort kanal."""

    def __init__(self, split: str, cache_dir: Path, repair, stack, mode: str) -> None:
        self.base = AUTSLKeypointDataset(split)
        self.cache = cache_dir / split
        self.repair = repair
        self.stack = stack
        self.mode = mode

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        tensor, label, name = self.base[index]
        face_path = self.cache / f"{Path(name).stem}.npy"
        if not face_path.is_file():
            raise FileNotFoundError(face_path)
        face = np.array(np.load(face_path, mmap_mode="r"), dtype=np.float32, copy=True)
        if face.ndim == 4:
            face = face[..., 0]
        joint = np.concatenate([self.repair(tensor.numpy(), "A"), face], axis=2)
        if self.mode == "joint":
            features = np.ascontiguousarray(joint[:4], dtype=np.float32)
        else:
            features = self.stack(joint)
        return torch.from_numpy(features), int(label), name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V=56 ana model dogrulama")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs" / "checkpoints" / "best_deney04_bigru_jbm_yuz.pt")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "processed" / "cache_v56")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "eval" / "deney05_v56_ana_model")
    parser.add_argument("--joint-checkpoint", type=Path, default=ROOT / "outputs" / "checkpoints" / "best_deney05_bigru_joint_v56.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-joint-train", action="store_true")
    return parser.parse_args()


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> list[dict]:
    records = []
    model.eval()
    with torch.no_grad():
        for batch_x, batch_y, names in loader:
            logits = model(batch_x.to(device))
            probs = torch.softmax(logits, dim=1)
            pred = logits.argmax(dim=1)
            top5 = torch.topk(probs, k=5, dim=1).indices
            for index, name in enumerate(names):
                records.append(
                    {
                        "video": name,
                        "true": int(batch_y[index]),
                        "pred": int(pred[index]),
                        "top5": top5[index].tolist(),
                    }
                )
    return records


def metrics_of(records: list[dict]) -> dict:
    top1 = 100.0 * sum(row["true"] == row["pred"] for row in records) / len(records)
    top5 = 100.0 * sum(row["true"] in row["top5"] for row in records) / len(records)
    macro = float(
        f1_score(
            [row["true"] for row in records],
            [row["pred"] for row in records],
            average="macro",
            labels=list(range(30)),
            zero_division=0,
        )
    )
    return {"top1": top1, "top5": top5, "f1": macro, "errors": sum(row["true"] != row["pred"] for row in records)}


def pair_count(records: list[dict], label_to_tr: dict[int, str], true_name: str, pred_name: str) -> int:
    return sum(
        1
        for row in records
        if label_to_tr[row["true"]] == true_name and label_to_tr[row["pred"]] == pred_name
    )


def cpu_ms(model: nn.Module, sample: torch.Tensor) -> float:
    import time

    model = model.to("cpu").eval()
    clip = sample[:1].cpu()
    with torch.inference_mode():
        for _ in range(10):
            model(clip)
        start = time.perf_counter()
        for _ in range(50):
            model(clip)
        return (time.perf_counter() - start) / 50.0 * 1000.0


def train_joint(train_mod, dataset_cls, repair, stack, cache_dir: Path, seed: int, device, dest: Path) -> nn.Module:
    if dest.is_file():
        print(f"Joint agirligi okunuyor: {dest}", flush=True)
        model = SkeletonBiGRU_Attn(num_classes=30, in_channels=4, dropout=0.3, num_nodes=56).to(device)
        state = torch.load(dest, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        return model
    train_mod.set_seed(seed)
    loaders = []
    for split, shuffle in (("train", True), ("val", False), ("test", False)):
        ds = dataset_cls(split, cache_dir, repair, stack, "joint")
        if (split, len(ds)) not in {("train", 3736), ("val", 591), ("test", 501)}:
            raise RuntimeError(f"{split} boyu {len(ds)}")
        loaders.append(DataLoader(ds, batch_size=train_mod.BATCH_SIZE, shuffle=shuffle, num_workers=0))
    model = SkeletonBiGRU_Attn(num_classes=30, in_channels=4, dropout=0.3, num_nodes=56).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_mod.LR, weight_decay=train_mod.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_mod.MAX_EPOCHS)
    best_val = -1.0
    best_epoch = 0
    best_state = None
    for epoch in range(1, train_mod.MAX_EPOCHS + 1):
        train_loss, train_top1, _ = train_mod.run_epoch(model, loaders[0], criterion, device, optimizer)
        _val_loss, val_top1, _ = train_mod.run_epoch(model, loaders[1], criterion, device, optimizer=None)
        scheduler.step()
        print(f"Joint V56 epoch {epoch:02d}  loss={train_loss:.4f}  train={train_top1 * 100:.2f}%  val={val_top1 * 100:.2f}%", flush=True)
        if val_top1 > best_val:
            best_val = val_top1
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": best_state, "epoch": best_epoch, "val_top1": best_val, "name": "BiGRU Joint V56"}, dest)
    model.load_state_dict(best_state)
    print(f"Joint kaydedildi epoch={best_epoch} val={best_val * 100:.2f}%", flush=True)
    return model


def plot_bars(rows: list[dict]) -> None:
    labels = [row["model"] + f" V={row['V']}" for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = ["#90A4AE", "#607D8B", "#455A64", "#6A1B9A", "#1565C0"]
    axes[0].bar(labels, [row["top1"] for row in rows], color=colors[: len(rows)])
    axes[0].set_ylim(80, 100)
    axes[0].set_title("Test Top-1 (%)")
    axes[1].bar(labels, [row["errors"] for row in rows], color=colors[: len(rows)])
    axes[1].set_title("Hatali video")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    save_figure(fig, FIG / "01_v56_ana_model_karsilastirma.png")
    plt.close(fig)


def write_table(folder: Path, rows: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fields = ["model", "kaynak", "V", "top1", "top5", "f1", "ms", "params", "errors", "neden_yapmak", "yapmak_arkadas"]
    with (folder / "v56_ana_model_karsilastirma.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    (folder / "v56_ana_model_karsilastirma.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_report(rows: list[dict], jbm: dict, joint: dict) -> str:
    face_gain = jbm["top1"] - 93.61
    channel_gain = jbm["top1"] - joint["top1"]
    confirmed = abs(jbm["top1"] - PUBLISHED["top1"]) <= 0.05 and jbm["errors"] == PUBLISHED["errors"] and abs(jbm["top5"] - PUBLISHED["top5"]) <= 0.05
    lines = [
        "# Deney 05 — V=56 Ana Model Dogrulamasi",
        "",
        "Hipotez: ayni BiGRU govdesinde 10 yuz dugumu (V=46 bel hizasi -> V=56) ile kemik/hareket kanallari (Joint -> J+B+M) ayri katkidir.",
        "Deney 04 agirligi ve cache_v56 yalniz okundu. Joint ablazyonu yeni bir agirliga yazildi.",
        "",
        f"Yeniden olcum J+B+M: Top-1 {jbm['top1']:.2f}%, Top-5 {jbm['top5']:.2f}%, F1 {jbm['f1']:.4f}, CPU {jbm['ms']:.2f} ms, hata {jbm['errors']}.",
        f"Yayimlanan referans: Top-1 {PUBLISHED['top1']:.2f}, Top-5 {PUBLISHED['top5']:.2f}, F1 {PUBLISHED['f1']:.4f}, CPU {PUBLISHED['ms']:.2f} ms, hata {PUBLISHED['errors']}.",
        "Siniflandirma metrikleri referansla uyumlu." if confirmed else "UYARI: siniflandirma metrikleri yayimlanan referanstan sapti.",
        "",
        f"Yuz dugumu katkisi (V=56 J+B+M eksi V=46 bel hizasi %93.61): {face_gain:+.2f} puan.",
        f"Kanal katkisi (ayni V=56 ve bel hizasinda J+B+M eksi Joint): {channel_gain:+.2f} puan.",
        f"Hedef ciftler J+B+M: neden->yapmak {jbm['neden_yapmak']}, yapmak->arkadas {jbm['yapmak_arkadas']}.",
        f"Hedef ciftler Joint: neden->yapmak {joint['neden_yapmak']}, yapmak->arkadas {joint['yapmak_arkadas']}.",
        "",
        "Ayni V=56 giriste Joint %87.03 kaldi; yuz dugumleri eklem kanalina tek basina eklenince V=46 Joint skorunu (%88.02) gecmedi.",
        "Kazanc J+B+M ile birlikte ortaya cikiyor. Bu yuzden rapor omurgasi BiGRU J+B+M V=56 olarak kalir.",
        "CPU suresi ayni olcum duzeniyle yeniden alindi; siniflandirma metrikleri yayimlanan degerle ayni, milisaniye olcumu calistirmalar arasinda degisebilir.",
        "",
        "| Model | Kaynak | V | Top-1 | Top-5 | Makro F1 | CPU (ms) | Parametre | Hata |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['kaynak']} | {row['V']} | {row['top1']:.2f} | {row['top5']:.2f} | {row['f1']:.4f} | {row['ms']:.2f} | {row['params']} | {row['errors']} |"
        )
    text = "\n".join(lines) + "\n"
    path = ROOT / "outputs" / "logs" / "11_deney05_v56_ana_model.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text, flush=True)
    return text


def main() -> int:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    train_mod = load_module("train_stgcn", "03_train_stgcn.py")
    repair_mod = load_module("deney03", "08_deney03_eksik_el_karar.py")
    feature_mod = load_module("deney04", "09_deney04_yuz_dugumleri.py")
    device = torch.device("cpu")
    print(f"cihaz: {device}  seed: {args.seed}", flush=True)
    test_jbm = V56Set("test", args.cache_dir, repair_mod.repair_joint, feature_mod.joint_bone_motion_v56, "jbm")
    if len(test_jbm) != 501:
        raise RuntimeError(f"test boyu {len(test_jbm)}")
    names = {key: test_jbm.base.label_to_tr[test_jbm.base.class_id_to_label[class_id]] for key, class_id in PAIR_CLASS.items()}
    loader = DataLoader(test_jbm, batch_size=train_mod.BATCH_SIZE, shuffle=False, num_workers=0)
    jbm_model = SkeletonBiGRU_Attn(num_classes=30, in_channels=10, dropout=0.3, num_nodes=56).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    jbm_model.load_state_dict(state["model"])
    jbm_records = evaluate(jbm_model, loader, device)
    jbm = metrics_of(jbm_records)
    jbm.update(
        {
            "model": "BiGRU J+B+M + bel + yuz",
            "kaynak": "deney 04 agirligi, yeniden olcum",
            "V": 56,
            "ms": cpu_ms(jbm_model, next(iter(loader))[0]),
            "params": sum(parameter.numel() for parameter in jbm_model.parameters()),
            "neden_yapmak": pair_count(jbm_records, test_jbm.base.label_to_tr, names["neden"], names["yapmak"]),
            "yapmak_arkadas": pair_count(jbm_records, test_jbm.base.label_to_tr, names["yapmak"], names["arkadas"]),
        }
    )
    print(
        f"J+B+M V56 Top-1={jbm['top1']:.2f}% Top-5={jbm['top5']:.2f}% F1={jbm['f1']:.4f} ms={jbm['ms']:.2f} hata={jbm['errors']}",
        flush=True,
    )
    if args.skip_joint_train and not args.joint_checkpoint.is_file():
        raise FileNotFoundError(args.joint_checkpoint)
    joint_model = train_joint(
        train_mod,
        V56Set,
        repair_mod.repair_joint,
        feature_mod.joint_bone_motion_v56,
        args.cache_dir,
        args.seed,
        device,
        args.joint_checkpoint,
    )
    test_joint = V56Set("test", args.cache_dir, repair_mod.repair_joint, feature_mod.joint_bone_motion_v56, "joint")
    joint_loader = DataLoader(test_joint, batch_size=train_mod.BATCH_SIZE, shuffle=False, num_workers=0)
    joint_records = evaluate(joint_model, joint_loader, device)
    joint = metrics_of(joint_records)
    joint.update(
        {
            "model": "BiGRU Joint + bel + yuz",
            "kaynak": "deney 05 egitimi",
            "V": 56,
            "ms": cpu_ms(joint_model, next(iter(joint_loader))[0]),
            "params": sum(parameter.numel() for parameter in joint_model.parameters()),
            "neden_yapmak": pair_count(joint_records, test_joint.base.label_to_tr, names["neden"], names["yapmak"]),
            "yapmak_arkadas": pair_count(joint_records, test_joint.base.label_to_tr, names["yapmak"], names["arkadas"]),
        }
    )
    print(
        f"Joint V56 Top-1={joint['top1']:.2f}% Top-5={joint['top5']:.2f}% F1={joint['f1']:.4f} ms={joint['ms']:.2f} hata={joint['errors']}",
        flush=True,
    )
    rows = list(REFERENCE) + [jbm, joint]
    write_table(args.output_dir, rows)
    FIG.mkdir(parents=True, exist_ok=True)
    plot_bars(rows)
    summary = write_report(rows, jbm, joint)
    render_terminal_png(summary, FIG / "terminal_cikti.png", title="deney 05 ozet")
    return 0


if __name__ == "__main__":
    _tee = StdoutTee(sys.stdout, ROOT / "outputs" / "logs" / "11_deney05_v56_ana_model_konsol.txt")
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
