#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V=56: 10 yuz dugumu + bel hizasi el duzeltmesi + J+B+M."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from multiprocessing import Pool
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
from src.data_prep.features import JBM_CHANNELS  # noqa: E402
from src.data_prep.normalizer import resample_temporal  # noqa: E402
from src.graph.topology_46 import NUM_NODES, build_edge_list  # noqa: E402
from src.model.alt_models import SkeletonBiGRU_Attn  # noqa: E402
from src.report.export import StdoutTee, render_terminal_png, save_figure  # noqa: E402

FIG = ROOT / "outputs" / "figures" / "deney_04_yuz_dugumleri"
LOG_MD = ROOT / "outputs" / "logs" / "deney_04_yuz_dugumleri.md"
CKPT = ROOT / "outputs" / "checkpoints" / "best_deney04_bigru_jbm_yuz.pt"
CKPT_STEP3 = ROOT / "outputs" / "checkpoints" / "best_deney03_bigru_jbm_eksikel.pt"
CACHE = ROOT / "data" / "processed" / "cache_v56"
FACE_NODES = 10
V56 = NUM_NODES + FACE_NODES
# MediaPipe FaceMesh: sag/sol kisiye gore. 46..55
FACE_INDEX = (
    (46, 53, 52, 65, 55, 70, 63, 105, 66, 107),
    (276, 283, 282, 295, 285, 300, 293, 334, 296, 336),
    (33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173),
    (263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398),
    (1,),
    (61,),
    (291,),
    (13,),
    (14,),
    (152,),
)
FACE_NAMES = (
    "sag kas",
    "sol kas",
    "sag goz",
    "sol goz",
    "burun",
    "agiz sag",
    "agiz sol",
    "ust dudak",
    "alt dudak",
    "cene",
)
FACE_EDGES = (
    (42, 50),
    (43, 50),
    (50, 46),
    (50, 47),
    (50, 48),
    (50, 49),
    (50, 51),
    (50, 52),
    (50, 53),
    (53, 54),
    (54, 55),
)
EDGES = tuple(build_edge_list()) + FACE_EDGES
MIMIC_CLASS = {22, 76, 65, 86, 100, 122}
GAZE_CLASS = {22, 76}
PRIOR = (
    ("STGCN_V46 Joint", 68.46, 97.41, 0.6773, 4.15),
    ("Adim 1 BiGRU Joint V=46", 88.02, 99.20, 0.8810, 2.74),
    ("Adim 2 BiGRU J+B+M V=46", 91.42, 99.40, 0.9145, 2.94),
    ("Adim 3 Bel hizasi V=46", 93.61, 99.40, 0.9362, 4.30),
)
_HOLISTIC = None


def load_module(name: str, filename: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _init_worker() -> None:
    global _HOLISTIC
    import mediapipe as mp

    _HOLISTIC = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def _mean_xyz(landmarks, indices: tuple[int, ...]) -> np.ndarray:
    points = [landmarks[index] for index in indices]
    return np.array(
        [
            float(np.mean([point.x for point in points])),
            float(np.mean([point.y for point in points])),
            float(np.mean([point.z for point in points])),
        ],
        dtype=np.float32,
    )


def _extract_one(job: tuple[str, str, str]) -> tuple[str, str, float, float]:
    import cv2

    video_path, dest_path, body_path = job
    dest = Path(dest_path)
    if dest.is_file():
        return Path(video_path).stem, "var", -1.0, -1.0
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened() or _HOLISTIC is None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.save(dest, np.zeros((4, 64, FACE_NODES), dtype=np.float32))
        return Path(video_path).stem, "video_acilamadi", -1.0, 0.0
    face_rows = []
    shoulder_rows = []
    present = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            results = _HOLISTIC.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if results.pose_landmarks is None:
                continue
            pose = results.pose_landmarks.landmark
            left = np.array([pose[11].x, pose[11].y, pose[11].z], dtype=np.float32)
            right = np.array([pose[12].x, pose[12].y, pose[12].z], dtype=np.float32)
            center = 0.5 * (left + right)
            width = float(np.linalg.norm(right - left))
            if width < 1e-6:
                width = 1.0
            shoulder = np.stack([(left - center) / width, (right - center) / width], axis=0)
            row = np.zeros((FACE_NODES, 4), dtype=np.float32)
            if results.face_landmarks is not None:
                present += 1
                landmarks = results.face_landmarks.landmark
                for node, indices in enumerate(FACE_INDEX):
                    row[node, :3] = (_mean_xyz(landmarks, indices) - center) / width
                    row[node, 3] = 1.0
            face_rows.append(row)
            shoulder_rows.append(np.concatenate([shoulder, np.ones((2, 1), dtype=np.float32)], axis=1))
    finally:
        cap.release()
    if not face_rows:
        seq = np.zeros((64, FACE_NODES, 4), dtype=np.float32)
        status = "pose_yok"
        mae = -1.0
        ratio = 0.0
    else:
        stacked = np.stack(face_rows, axis=0)
        seq = resample_temporal(stacked, target_t=64)
        shoulders = resample_temporal(np.stack(shoulder_rows, axis=0), target_t=64)
        body = np.load(body_path)
        if body.ndim == 4:
            body = body[..., 0]
        mae = float(np.mean(np.abs(body[:3, :, 42:44] - np.transpose(shoulders[:, :, :3], (2, 0, 1)))))
        status = "ok"
        ratio = present / len(face_rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    packed = np.transpose(seq, (2, 0, 1)).astype(np.float32)
    np.save(dest, packed)
    return Path(video_path).stem, status, mae, ratio


def build_jobs() -> list[tuple[str, str, str]]:
    jobs = []
    for split in ("train", "val", "test"):
        ds = AUTSLKeypointDataset(split)
        video_dir = ROOT / "data" / "raw" / "AUTSL" / split
        out_dir = CACHE / split
        for npy_path, _label, filename in ds.samples:
            jobs.append((str(video_dir / filename), str(out_dir / f"{Path(filename).stem}.npy"), str(npy_path)))
    return jobs


def ensure_face_cache() -> dict:
    jobs = build_jobs()
    pending = [job for job in jobs if not Path(job[1]).is_file()]
    print(f"yuz onbellek: {len(jobs) - len(pending)} hazir, {len(pending)} cikarilacak", flush=True)
    rows = []
    if pending:
        with Pool(processes=2, initializer=_init_worker) as pool:
            for done, row in enumerate(pool.imap_unordered(_extract_one, pending, chunksize=4), start=1):
                rows.append(row)
                if done % 25 == 0 or done == len(pending):
                    print(f"  yuz cikarim {done}/{len(pending)}", flush=True)
    maes = [row[2] for row in rows if row[2] >= 0.0]
    ratios = [row[3] for row in rows if row[3] >= 0.0]
    summary = {
        "n": len(jobs),
        "new": len(pending),
        "mae": float(np.median(maes)) if maes else -1.0,
        "face_ratio": float(np.mean(ratios)) if ratios else -1.0,
        "fail": sum(row[1] not in {"ok", "var"} for row in rows),
    }
    print(
        f"omuz hizalama medyan MAE={summary['mae']:.4f}  yuz gorunen kare={summary['face_ratio']:.3f}  sorun={summary['fail']}",
        flush=True,
    )
    return summary


def joint_bone_motion_v56(joint: np.ndarray) -> np.ndarray:
    xyz = joint[:3]
    bone = np.zeros_like(xyz, dtype=np.float32)
    counts = np.zeros(xyz.shape[2], dtype=np.float32)
    for source, target in EDGES:
        bone[:, :, target] += xyz[:, :, target] - xyz[:, :, source]
        counts[target] += 1.0
    active = counts > 0
    bone[:, :, active] /= counts[active]
    motion = np.zeros_like(xyz, dtype=np.float32)
    if xyz.shape[1] > 1:
        motion[:, :-1, :] = xyz[:, 1:, :] - xyz[:, :-1, :]
    return np.ascontiguousarray(np.concatenate([joint[:4], bone, motion], axis=0), dtype=np.float32)


class FaceJBM(Dataset):
    def __init__(self, split: str, repair) -> None:
        self.base = AUTSLKeypointDataset(split)
        self.repair = repair
        self.cache = CACHE / split

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        tensor, label, name = self.base[index]
        face_path = self.cache / f"{Path(name).stem}.npy"
        face = np.load(face_path) if face_path.is_file() else np.zeros((4, 64, FACE_NODES), dtype=np.float32)
        if face.ndim == 4:
            face = face[..., 0]
        repaired = self.repair(tensor.numpy(), "A")
        joint = np.concatenate([repaired, face], axis=2)
        return torch.from_numpy(joint_bone_motion_v56(joint)), label, name


def mimic_error(records: list[dict], label_to_class: dict[int, int]) -> tuple[int, int]:
    wrong = [row for row in records if row["true"] != row["pred"]]
    hit = 0
    for row in wrong:
        true_id = label_to_class[row["true"]]
        pred_id = label_to_class[row["pred"]]
        pair = {true_id, pred_id}
        if true_id in GAZE_CLASS or pred_id in GAZE_CLASS or pair <= {65, 86} or pair <= {100, 122}:
            hit += 1
    return len(wrong), hit


def pair_lines(records: list[dict], label_to_tr: dict[int, str], limit: int = 12) -> list[str]:
    counts: dict[tuple[str, str], int] = {}
    for row in records:
        if row["true"] == row["pred"]:
            continue
        key = (label_to_tr[row["true"]], label_to_tr[row["pred"]])
        counts[key] = counts.get(key, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    return [f"- {true} -> {pred}: {count}" for (true, pred), count in ordered[:limit]]


def analyze_step3(train_mod, repair_ds, device) -> dict:
    dataset = repair_ds("test", "B")
    loader = DataLoader(dataset, batch_size=train_mod.BATCH_SIZE, shuffle=False, num_workers=0)
    model = SkeletonBiGRU_Attn(num_classes=30, in_channels=JBM_CHANNELS, dropout=0.3).to(device)
    state = torch.load(CKPT_STEP3, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    _loss, top1, records = train_mod.run_epoch(model, loader, nn.CrossEntropyLoss(), device, optimizer=None)
    class_of = {label: class_id for class_id, label in dataset.base.class_id_to_label.items()}
    wrong, mimic = mimic_error(records, class_of)
    print(f"Adim 3 Yontem B yeniden olcum top1={top1 * 100:.2f}% hata={wrong} mimik={mimic}", flush=True)
    return {
        "top1": top1 * 100.0,
        "wrong": wrong,
        "mimic": mimic,
        "lines": pair_lines(records, dataset.base.label_to_tr),
        "label_to_class": class_of,
    }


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
        elapsed = time.perf_counter() - start
    return elapsed / 50.0 * 1000.0


def train_v56(train_mod, repair, device) -> dict:
    train_mod.set_seed(train_mod.SEED)
    train_ds = FaceJBM("train", repair)
    val_ds = FaceJBM("val", repair)
    test_ds = FaceJBM("test", repair)
    print(f"V56 ornek train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}", flush=True)
    if (len(train_ds), len(val_ds), len(test_ds)) != (3736, 591, 501):
        raise RuntimeError("Beklenen bolunme 3736/591/501 degil")
    loaders = (
        DataLoader(train_ds, batch_size=train_mod.BATCH_SIZE, shuffle=True, num_workers=0),
        DataLoader(val_ds, batch_size=train_mod.BATCH_SIZE, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=train_mod.BATCH_SIZE, shuffle=False, num_workers=0),
    )
    model = SkeletonBiGRU_Attn(num_classes=30, in_channels=JBM_CHANNELS, dropout=0.3, num_nodes=V56).to(device)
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
        history.append({"epoch": epoch, "train_loss": train_loss, "val_top1": val_top1})
        print(
            f"V56 epoch {epoch:02d}  loss={train_loss:.4f}  train={train_top1 * 100:.2f}%  val={val_top1 * 100:.2f}%",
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
    params = sum(parameter.numel() for parameter in model.parameters())
    return {
        "top1": top1 * 100.0,
        "top5": top5 * 100.0,
        "f1": macro,
        "params": params,
        "ms": cpu_ms(model, next(iter(loaders[2]))[0]),
        "best_epoch": best_epoch,
        "best_val": best_val * 100.0,
        "history": history,
        "records": records,
        "state": best_state,
        "label_to_tr": test_ds.base.label_to_tr,
        "class_of": {label: class_id for class_id, label in test_ds.base.class_id_to_label.items()},
    }


def plot_progress(top1: float) -> None:
    labels = ["STGCN", "Adim1", "Adim2", "Adim3", "Adim4 V56"]
    values = [row[1] for row in PRIOR] + [top1]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(labels, values, marker="o", color="#6A1B9A")
    ax.set_ylim(60, 100)
    ax.set_ylabel("Test Top-1 (%)")
    ax.set_title("Ablasyon ilerlemesi")
    fig.tight_layout()
    save_figure(fig, FIG / "01_ablasyon_ilerleme.png")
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


def plot_confusion(result: dict) -> None:
    truths = [row["true"] for row in result["records"]]
    preds = [row["pred"] for row in result["records"]]
    matrix = confusion_matrix(truths, preds, labels=list(range(30)))
    ticks = [result["label_to_tr"][i] for i in range(30)]
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(matrix, cmap="Purples")
    ax.set_xticks(range(30))
    ax.set_yticks(range(30))
    ax.set_xticklabels(ticks, rotation=90, fontsize=7)
    ax.set_yticklabels(ticks, fontsize=7)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(f"V=56 J+B+M + bel hizasi | n={len(truths)}")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(fig, FIG / "03_confusion_matrix_v56.png")
    plt.close(fig)


def write_report(cache: dict, step3: dict, result: dict, wrong: int, mimic: int) -> str:
    gain = result["top1"] - PRIOR[3][1]
    if gain >= 0.5:
        decision = (
            "10 yuz dugumu eklenir. Test Top-1 artisi canli sistemdeki ek maliyeti karsilar; "
            "V=56, bel hizasi el duzeltmesi ve J+B+M ile secilen modeldir."
        )
    else:
        decision = "Yuz dugumleri canli sisteme eklenmez. Top-1 artisi, 10 ek dugum ve yuz cikarim maliyetini karsilamiyor. V=46 J+B+M + bel hizasi yeterli."
    lines = [
        "# Deney 04 — Secici Yuz Dugumleri (V=56)",
        "",
        "El duzeltmesi Adim 3 Yontem A (bel hizasi). Boylece Adim 3 test skoru %93.61 ile tek fark 10 yuz dugumudur.",
        "Yontem B ara hareket, uzun kesintide zaten bel hizasina duser; bu deney yuz etkisini A uzerinden olcer.",
        "Yuz noktalari data/processed/cache_v56 altina yazildi. keypoints_v46 dosyalarina yazilmaz.",
        f"Omuz hizalama medyan MAE={cache['mae']:.4f}. Yuz gorunen kare orani={cache['face_ratio']:.3f}.",
        "Dugumler: " + ", ".join(f"{46 + i} {name}" for i, name in enumerate(FACE_NAMES)) + ".",
        "",
        "## Adim 3 kalan hatalar",
        "",
        "Yontem A test hatasi 501 videoda yaklasik 32 (%93.61). O model ayri kaydedilmedi.",
        f"Kayitli Yontem B agirligi yeniden olculdu: Top-1 {step3['top1']:.2f}%, hatali video {step3['wrong']}.",
        f"Bunlarin {step3['mimic']} tanesi mimik/bakis cifti (gormek/bakmak, evet/hayir veya iyi/kotu). Oran %{100.0 * step3['mimic'] / max(step3['wrong'], 1):.1f}.",
        "",
        *step3["lines"],
        "",
        "## Ilerleme",
        "",
        "| Asama | Top-1 (%) | Top-5 (%) | Makro F1 | CPU (ms) | Parametre | Boyut (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, top1, top5, f1, ms in PRIOR:
        lines.append(f"| {name} | {top1:.2f} | {top5:.2f} | {f1:.4f} | {ms:.2f} |  |  |")
    lines.append(
        f"| Adim 3 Yontem B | 93.21 | 99.60 | 0.9311 | 3.11 | 220190 | 0.847 |"
    )
    lines.append(
        f"| Adim 4 V=56 bel hizasi + yuz | {result['top1']:.2f} | {result['top5']:.2f} | {result['f1']:.4f} | "
        f"{result['ms']:.2f} | {result['params']} | {result['mb']:.3f} |"
    )
    lines.extend(
        [
            "",
            f"V=56 hatali video {wrong}, mimik cifti {mimic} (%{100.0 * mimic / max(wrong, 1):.1f}).",
            f"En iyi epoch {result['best_epoch']}, val Top-1 {result['best_val']:.2f}%.",
            f"Adim 3 A skoruna gore Top-1 {gain:+.2f} puan.",
            "",
            "## Karar",
            "",
            decision,
            "",
            "V=56 kalan karisikliklar:",
            "",
            *pair_lines(result["records"], result["label_to_tr"]),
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
    train_mod = load_module("train_stgcn", "03_train_stgcn.py")
    repair_mod = load_module("deney03", "08_deney03_eksik_el_karar.py")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"cihaz: {device}", flush=True)
    FIG.mkdir(parents=True, exist_ok=True)
    step3 = analyze_step3(train_mod, repair_mod.RepairedJBM, device)
    cache = ensure_face_cache()
    result = train_v56(train_mod, repair_mod.repair_joint, device)
    wrong, mimic = mimic_error(result["records"], result["class_of"])
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": result["state"], "epoch": result["best_epoch"], "val_top1": result["best_val"] / 100.0, "name": "V56"},
        CKPT,
    )
    result["mb"] = CKPT.stat().st_size / (1024 * 1024)
    print(
        f"V56 TEST top1={result['top1']:.2f}% top5={result['top5']:.2f}% f1={result['f1']:.4f} ms={result['ms']:.2f}",
        flush=True,
    )
    plot_progress(result["top1"])
    plot_curves(result["history"])
    plot_confusion(result)
    summary = write_report(cache, step3, result, wrong, mimic)
    render_terminal_png(summary, FIG / "terminal_cikti.png", title="deney 04 ozet")
    open_summary_window()
    return 0


if __name__ == "__main__":
    _tee = StdoutTee(sys.stdout, ROOT / "outputs" / "logs" / "deney_04_yuz_dugumleri_konsol.txt")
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
