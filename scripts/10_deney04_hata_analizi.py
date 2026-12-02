#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V=56 test cikarimi ve kalan hata ciftlerinin incelenmesi. Agirlik ve onbellek salt okunur."""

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
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep.dataset import AUTSLKeypointDataset  # noqa: E402
from src.data_prep.features import JBM_CHANNELS  # noqa: E402
from src.model.alt_models import SkeletonBiGRU_Attn  # noqa: E402
from src.report.export import StdoutTee, render_terminal_png, save_figure  # noqa: E402

PAIR_CLASS = {"neden": 137, "yapmak": 209, "arkadas": 15}
ZERO = 1e-6


def load_module(name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReadOnlyV56(Dataset):
    def __init__(self, split: str, cache_dir: Path, repair, stack) -> None:
        self.base = AUTSLKeypointDataset(split)
        self.cache = cache_dir / split
        self.repair = repair
        self.stack = stack

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        tensor, label, name = self.base[index]
        face_path = self.cache / f"{Path(name).stem}.npy"
        if not face_path.is_file():
            raise FileNotFoundError(face_path)
        face = np.load(face_path, mmap_mode="r")
        face = np.array(face, dtype=np.float32, copy=True)
        if face.ndim == 4:
            face = face[..., 0]
        repaired = self.repair(tensor.numpy(), "A")
        joint = np.concatenate([repaired, face], axis=2)
        return torch.from_numpy(self.stack(joint)), int(label), name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V=56 test hata analizi")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs" / "checkpoints" / "best_deney04_bigru_jbm_yuz.pt")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "processed" / "cache_v56")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "eval" / "deney04_v56")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--expected-top1", type=float, default=95.41)
    parser.add_argument("--expected-top5", type=float, default=99.20)
    parser.add_argument("--expected-errors", type=int, default=23)
    parser.add_argument("--tolerance", type=float, default=0.05)
    return parser.parse_args()


def predict(model, loader, device) -> list[dict]:
    rows = []
    model.eval()
    with torch.no_grad():
        for batch_x, batch_y, names in loader:
            logits = model(batch_x.to(device)).cpu()
            probs = torch.softmax(logits, dim=1)
            order = torch.argsort(logits, dim=1, descending=True)
            for index, name in enumerate(names):
                true_id = int(batch_y[index])
                ranking = order[index].tolist()
                top5 = ranking[:5]
                top_logit = float(logits[index, ranking[0]])
                second_logit = float(logits[index, ranking[1]])
                rows.append(
                    {
                        "video_id": name,
                        "true_label_id": true_id,
                        "pred_top1_id": int(ranking[0]),
                        "pred_top1_prob": float(probs[index, ranking[0]]),
                        "true_label_prob": float(probs[index, true_id]),
                        "logit_margin": top_logit - second_logit,
                        "top5_ids": top5,
                        "top5_probs": [float(probs[index, label]) for label in top5],
                        "true_label_rank": ranking.index(true_id) + 1,
                        "second_id": int(ranking[1]),
                    }
                )
    return rows


def attach_names(rows: list[dict], label_to_tr: dict[int, str]) -> None:
    for row in rows:
        row["true_label_name"] = label_to_tr[row["true_label_id"]]
        row["pred_top1_name"] = label_to_tr[row["pred_top1_id"]]
        row["top5_names"] = [label_to_tr[label] for label in row["top5_ids"]]
        row["is_correct"] = row["true_label_id"] == row["pred_top1_id"]
        row["second_name"] = label_to_tr[row["second_id"]]


def write_predictions(path: Path, rows: list[dict]) -> None:
    fields = [
        "video_id",
        "true_label_id",
        "true_label_name",
        "pred_top1_id",
        "pred_top1_name",
        "is_correct",
        "pred_top1_prob",
        "true_label_prob",
        "logit_margin",
        "top5_ids",
        "top5_names",
        "top5_probs",
        "true_label_rank",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{key: row[key] for key in fields if key not in {"top5_ids", "top5_names", "top5_probs"}},
                    "top5_ids": "|".join(str(item) for item in row["top5_ids"]),
                    "top5_names": "|".join(row["top5_names"]),
                    "top5_probs": "|".join(f"{item:.6f}" for item in row["top5_probs"]),
                }
            )


def write_confusion(folder: Path, rows: list[dict], label_to_tr: dict[int, str]) -> np.ndarray:
    labels = list(range(len(label_to_tr)))
    matrix = confusion_matrix(
        [row["true_label_id"] for row in rows],
        [row["pred_top1_id"] for row in rows],
        labels=labels,
    )
    names = [label_to_tr[label] for label in labels]
    csv_path = folder / "confusion_matrix.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gercek"] + names)
        for name, line in zip(names, matrix.tolist()):
            writer.writerow([name] + line)
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(matrix, cmap="Purples")
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(f"V=56 test karisiklik | n={len(rows)}")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(fig, folder / "confusion_matrix.png")
    save_figure(fig, ROOT / "outputs" / "figures" / "10_deney04_hata_analizi" / "confusion_matrix.png")
    plt.close(fig)
    return matrix


def error_pairs(rows: list[dict]) -> list[dict]:
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        if row["is_correct"]:
            continue
        key = (row["true_label_name"], row["pred_top1_name"])
        counts[key] = counts.get(key, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    return [{"true": true, "pred": pred, "count": count} for (true, pred), count in ordered if count > 0]


def pair_block(rows: list[dict], true_name: str, pred_name: str) -> dict:
    chosen = [row for row in rows if row["true_label_name"] == true_name and row["pred_top1_name"] == pred_name]
    if not chosen:
        return {
            "true": true_name,
            "pred": pred_name,
            "count": 0,
            "mean_pred_prob": None,
            "mean_logit_margin": None,
            "true_in_top5": 0,
        }
    return {
        "true": true_name,
        "pred": pred_name,
        "count": len(chosen),
        "mean_pred_prob": float(np.mean([row["pred_top1_prob"] for row in chosen])),
        "mean_logit_margin": float(np.mean([row["logit_margin"] for row in chosen])),
        "true_in_top5": sum(row["true_label_rank"] <= 5 for row in chosen),
    }


def video_frame_count(path: Path) -> int | None:
    if not path.is_file():
        return None
    import cv2

    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


def quality_summary(cache_path: Path, body_path: Path) -> dict:
    face = np.array(np.load(cache_path, mmap_mode="r"), dtype=np.float32, copy=True)
    body = np.array(np.load(body_path, mmap_mode="r"), dtype=np.float32, copy=True)
    if face.ndim == 4:
        face = face[..., 0]
    if body.ndim == 4:
        body = body[..., 0]
    face_xyz = face[:3]
    body_xyz = body[:3]
    face_jump = np.abs(np.diff(face_xyz, axis=1)).mean(axis=(0, 2)) if face_xyz.shape[1] > 1 else np.zeros(1)
    body_jump = np.abs(np.diff(body_xyz, axis=1)).mean(axis=(0, 2)) if body_xyz.shape[1] > 1 else np.zeros(1)
    left = np.all(np.abs(body_xyz[:, :, 0:21]) < ZERO, axis=(0, 2))
    right = np.all(np.abs(body_xyz[:, :, 21:42]) < ZERO, axis=(0, 2))
    return {
        "cache_key": cache_path.stem,
        "face_nan_ratio": float(np.isnan(face).mean()),
        "face_zero_ratio": float(np.mean(np.all(np.abs(face_xyz) < ZERO, axis=0))),
        "face_conf_mean": float(np.nanmean(face[3])) if face.shape[0] > 3 else 0.0,
        "face_max_jump": float(face_jump.max()),
        "body_nan_ratio": float(np.isnan(body).mean()),
        "body_hand_zero_frame_ratio": float(np.mean(left | right)),
        "body_max_jump": float(body_jump.max()),
    }


def write_errors(path: Path, rows: list[dict], dataset: ReadOnlyV56, split: str) -> None:
    fields = [
        "video_id",
        "video_path",
        "frame_count",
        "cache_key",
        "true_label_name",
        "pred_top1_name",
        "pred_top1_prob",
        "true_label_prob",
        "logit_margin",
        "true_label_rank",
        "top5_names",
        "face_nan_ratio",
        "face_zero_ratio",
        "face_conf_mean",
        "face_max_jump",
        "body_nan_ratio",
        "body_hand_zero_frame_ratio",
        "body_max_jump",
        "error_category",
        "notes",
    ]
    video_dir = ROOT / "data" / "raw" / "AUTSL" / split
    body_of = {name: npy for npy, _label, name in dataset.base.samples}
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if row["is_correct"]:
                continue
            video = video_dir / row["video_id"]
            cache_path = dataset.cache / f"{Path(row['video_id']).stem}.npy"
            stats = quality_summary(cache_path, body_of[row["video_id"]])
            writer.writerow(
                {
                    "video_id": row["video_id"],
                    "video_path": str(video),
                    "frame_count": "" if (count := video_frame_count(video)) is None else count,
                    "cache_key": stats["cache_key"],
                    "true_label_name": row["true_label_name"],
                    "pred_top1_name": row["pred_top1_name"],
                    "pred_top1_prob": f"{row['pred_top1_prob']:.6f}",
                    "true_label_prob": f"{row['true_label_prob']:.6f}",
                    "logit_margin": f"{row['logit_margin']:.6f}",
                    "true_label_rank": row["true_label_rank"],
                    "top5_names": "|".join(row["top5_names"]),
                    "face_nan_ratio": f"{stats['face_nan_ratio']:.6f}",
                    "face_zero_ratio": f"{stats['face_zero_ratio']:.6f}",
                    "face_conf_mean": f"{stats['face_conf_mean']:.6f}",
                    "face_max_jump": f"{stats['face_max_jump']:.6f}",
                    "body_nan_ratio": f"{stats['body_nan_ratio']:.6f}",
                    "body_hand_zero_frame_ratio": f"{stats['body_hand_zero_frame_ratio']:.6f}",
                    "body_max_jump": f"{stats['body_max_jump']:.6f}",
                    "error_category": "",
                    "notes": "",
                }
            )


def write_near_misses(path: Path, rows: list[dict], target_names: set[str]) -> None:
    errors = [row for row in rows if not row["is_correct"]]
    margin_cut = float(np.median([row["logit_margin"] for row in errors])) if errors else 0.0
    fields = [
        "near_miss_type",
        "video_id",
        "true_label_name",
        "pred_top1_name",
        "second_name",
        "pred_top1_prob",
        "true_label_prob",
        "logit_margin",
        "true_label_rank",
        "top5_names",
    ]
    selected = []
    for row in errors:
        tags = []
        if row["true_label_rank"] == 2:
            tags.append("error_rank2")
        if row["logit_margin"] <= margin_cut:
            tags.append("error_low_margin")
        if tags:
            selected.append(( "|".join(tags), row))
    for row in rows:
        if row["is_correct"] and row["second_name"] in target_names:
            selected.append(("correct_second_is_target", row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for tag, row in selected:
            writer.writerow(
                {
                    "near_miss_type": tag,
                    "video_id": row["video_id"],
                    "true_label_name": row["true_label_name"],
                    "pred_top1_name": row["pred_top1_name"],
                    "second_name": row["second_name"],
                    "pred_top1_prob": f"{row['pred_top1_prob']:.6f}",
                    "true_label_prob": f"{row['true_label_prob']:.6f}",
                    "logit_margin": f"{row['logit_margin']:.6f}",
                    "true_label_rank": row["true_label_rank"],
                    "top5_names": "|".join(row["top5_names"]),
                }
            )


def main() -> int:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    repair_mod = load_module("deney03", "08_deney03_eksik_el_karar.py")
    feature_mod = load_module("deney04", "09_deney04_yuz_dugumleri.py")
    dataset = ReadOnlyV56(args.split, args.cache_dir, repair_mod.repair_joint, feature_mod.joint_bone_motion_v56)
    label_to_tr = dataset.base.label_to_tr
    class_to_label = dataset.base.class_id_to_label
    names = {key: label_to_tr[class_to_label[class_id]] for key, class_id in PAIR_CLASS.items()}
    device = torch.device("cpu")
    model = SkeletonBiGRU_Attn(num_classes=30, in_channels=JBM_CHANNELS, dropout=0.3, num_nodes=56).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    rows = predict(model, loader, device)
    attach_names(rows, label_to_tr)
    correct = sum(row["is_correct"] for row in rows)
    top5_hits = sum(row["true_label_rank"] <= 5 for row in rows)
    top1 = 100.0 * correct / len(rows)
    top5 = 100.0 * top5_hits / len(rows)
    errors = len(rows) - correct
    print(f"ornek={len(rows)}  Top-1={top1:.2f}%  Top-5={top5:.2f}%  hata={errors}", flush=True)
    if abs(top1 - args.expected_top1) > args.tolerance or abs(top5 - args.expected_top5) > args.tolerance or errors != args.expected_errors:
        print(
            f"UYARI: beklenen Top-1 {args.expected_top1:.2f}, Top-5 {args.expected_top5:.2f}, hata {args.expected_errors}",
            flush=True,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(args.output_dir / "predictions_all.csv", rows)
    write_errors(args.output_dir / "errors_23.csv", rows, dataset, args.split)
    write_confusion(args.output_dir, rows, label_to_tr)
    pairs = error_pairs(rows)
    print("hata ciftleri:", flush=True)
    for pair in pairs:
        print(f"  {pair['true']} -> {pair['pred']}: {pair['count']}", flush=True)
    directions = [
        pair_block(rows, names["neden"], names["yapmak"]),
        pair_block(rows, names["yapmak"], names["neden"]),
        pair_block(rows, names["yapmak"], names["arkadas"]),
        pair_block(rows, names["arkadas"], names["yapmak"]),
    ]
    payload = {"names": names, "directions": directions, "error_pairs": pairs}
    (args.output_dir / "target_pairs_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_near_misses(args.output_dir / "near_misses.csv", rows, set(names.values()))
    for block in directions:
        print(
            f"{block['true']} -> {block['pred']}: n={block['count']}  guven={block['mean_pred_prob']}  marj={block['mean_logit_margin']}  top5={block['true_in_top5']}",
            flush=True,
        )
    summary = "\n".join(
        [
            f"Top-1 {top1:.2f}%  Top-5 {top5:.2f}%  hata {errors}",
            *[f"{pair['true']} -> {pair['pred']}: {pair['count']}" for pair in pairs[:12]],
        ]
    )
    render_terminal_png(summary, ROOT / "outputs" / "figures" / "10_deney04_hata_analizi" / "terminal_cikti.png", title="deney 04 hata analizi")
    return 0


if __name__ == "__main__":
    _args = parse_args()
    _tee = StdoutTee(sys.stdout, ROOT / "outputs" / "logs" / "10_deney04_hata_analizi_konsol.txt")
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
