"""
AUTSL 46 dugum keypoint veri kumesi.

- 30 prototip ClassId -> model etiketi 0..29
- model etiketi -> SignList Turkce gloss
- data/processed/keypoints_v46/{split}/{stem}.npy
- cikti tensör: (4, 64, 46) float32  (M=1 sikistirilmis)
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_prep.normalizer import NUM_CHANNELS, TARGET_T  # noqa: E402
from src.graph.topology_46 import NUM_NODES  # noqa: E402

SPLITS = ("train", "val", "test")
TENSOR_SHAPE = (NUM_CHANNELS, TARGET_T, NUM_NODES)  # (4, 64, 46)
_CONF_EPS = 1e-6
_SUBSET_SEED = 42
# Sol el 0-20, sag el 21-41; eksik el enterpolasyonu yalniz bu dugumlerde
_HAND_NODES = np.arange(0, 42, dtype=np.int64)


def project_root() -> Path:
    if (ROOT / "data" / "raw" / "AUTSL").exists():
        return ROOT
    cwd = Path.cwd().resolve()
    if (cwd / "data" / "raw" / "AUTSL").exists():
        return cwd
    return ROOT


def load_prototype_ids(proto_path: Path) -> List[int]:
    ids: List[int] = []
    for line in proto_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        ids.append(int(text.split(",")[0].strip()))
    if not ids:
        raise ValueError(f"Prototip sinif listesi bos: {proto_path}")
    return ids


def load_signlist_tr(signlist_path: Path) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    with signlist_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"SignList bos: {signlist_path}")
        fields = {name.lower().strip(): name for name in reader.fieldnames if name}
        id_col = fields.get("classid") or fields.get("class_id") or fields.get("id")
        tr_col = fields.get("tr") or fields.get("turkish")
        if id_col is None or tr_col is None:
            raise ValueError(f"SignList sutunlari bulunamadi: {reader.fieldnames}")
        for row in reader:
            mapping[int(float(str(row[id_col]).strip()))] = str(row[tr_col]).strip()
    return mapping


def build_label_maps(
    proto_path: Optional[Path] = None,
    signlist_path: Optional[Path] = None,
) -> Tuple[Dict[int, int], Dict[int, str]]:
    """
    Prototip ClassId listesini ardışık etiketlere ve Turkce glossa baglar.

    Donus
    -----
    class_id_to_label : AUTSL ClassId -> 0..29 (prototype_classes.txt sirasi)
    label_to_tr : 0..29 -> SignList TR kelime adi
    """
    root = project_root()
    proto_path = proto_path or (root / "outputs" / "prototype_classes.txt")
    signlist_path = signlist_path or (root / "data" / "raw" / "AUTSL" / "SignList_ClassId_TR_EN.csv")

    class_ids = load_prototype_ids(proto_path)
    gloss = load_signlist_tr(signlist_path)

    class_id_to_label: Dict[int, int] = {}
    label_to_tr: Dict[int, str] = {}
    for label, class_id in enumerate(class_ids):
        if class_id not in gloss:
            raise KeyError(f"ClassId {class_id} SignList icinde yok: {signlist_path}")
        class_id_to_label[class_id] = label
        label_to_tr[label] = gloss[class_id]
    return class_id_to_label, label_to_tr


def _read_split_csv(path: Path) -> List[Tuple[str, int]]:
    rows: List[Tuple[str, int]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for i, parts in enumerate(reader):
            if not parts or all(not str(p).strip() for p in parts):
                continue
            if len(parts) < 2:
                continue
            filename = str(parts[0]).strip()
            class_raw = str(parts[1]).strip()
            if i == 0 and not class_raw.lstrip("-").isdigit():
                continue
            rows.append((filename, int(float(class_raw))))
    return rows


def interpolate_missing_hands(tensor: np.ndarray) -> np.ndarray:
    """
    Confidence kanali 0 olan el dugumlerini ayni videodaki gecerli karelerden doldurur.

    tensor: (4, T, V) float32
    Gecerli kare: ilgili dugumde confidence > 0.
    Iki gecerli kare arasinda lineer; yalnizca bir taraf varsa o kare tutulur.
    Hic gecerli kare yoksa dugum oldugu gibi kalir.
    """
    if tensor.ndim != 3 or tensor.shape[0] != NUM_CHANNELS:
        raise ValueError(f"(4, T, V) bekleniyor, gelen={tensor.shape}")
    out = np.array(tensor, dtype=np.float32, copy=True)
    times = np.arange(out.shape[1], dtype=np.float64)
    conf = out[3]
    for node in _HAND_NODES:
        valid = conf[:, node] > _CONF_EPS
        if valid.all() or not valid.any():
            continue
        src_t = times[valid]
        for channel in range(NUM_CHANNELS):
            out[channel, :, node] = np.interp(
                times, src_t, out[channel, valid, node]
            ).astype(np.float32)
    return out


class AUTSLKeypointDataset(Dataset):
    """
    split: train | val | test
    subset_ratio: 1.0 tum ornekler; < 1 ise her siniftan ayni oran (seed=42)
    interpolate_missing: eksik el karelerini lineer doldur
    """

    def __init__(
        self,
        split: str,
        subset_ratio: float = 1.0,
        interpolate_missing: bool = False,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split {split!r} gecersiz; beklenen: {SPLITS}")
        if not 0.0 < subset_ratio <= 1.0:
            raise ValueError(f"subset_ratio (0, 1] araliginda olmali, gelen={subset_ratio}")

        self.split = split
        self.subset_ratio = float(subset_ratio)
        self.interpolate_missing = bool(interpolate_missing)

        root = project_root()
        self.root = root
        self.class_id_to_label, self.label_to_tr = build_label_maps()

        csv_path = root / "data" / "raw" / "AUTSL" / f"{split}.csv"
        npy_dir = root / "data" / "processed" / "keypoints_v46" / split
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        if not npy_dir.exists():
            raise FileNotFoundError(npy_dir)

        samples: List[Tuple[Path, int, str]] = []
        allowed = set(self.class_id_to_label)
        for filename, class_id in _read_split_csv(csv_path):
            if class_id not in allowed:
                continue
            npy_path = npy_dir / f"{Path(filename).stem}.npy"
            if not npy_path.is_file():
                continue
            samples.append((npy_path, self.class_id_to_label[class_id], filename))

        self.samples = _apply_subset_ratio(samples, self.subset_ratio)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, str]:
        npy_path, label, video_name = self.samples[index]
        array = np.load(npy_path)
        if array.ndim == 4 and array.shape[-1] == 1:
            array = array[..., 0]
        array = np.asarray(array, dtype=np.float32)
        if tuple(array.shape) != TENSOR_SHAPE:
            raise ValueError(f"{npy_path.name} sekli {array.shape}, beklenen {TENSOR_SHAPE}")
        if self.interpolate_missing:
            array = interpolate_missing_hands(array)
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        return tensor, label, video_name


def _apply_subset_ratio(
    samples: Sequence[Tuple[Path, int, str]],
    subset_ratio: float,
) -> List[Tuple[Path, int, str]]:
    if subset_ratio >= 1.0:
        return list(samples)

    grouped: Dict[int, List[Tuple[Path, int, str]]] = defaultdict(list)
    for item in samples:
        grouped[item[1]].append(item)

    rng = np.random.default_rng(_SUBSET_SEED)
    selected: List[Tuple[Path, int, str]] = []
    for label in sorted(grouped):
        group = grouped[label]
        count = len(group)
        keep = int(round(count * subset_ratio))
        keep = min(max(keep, 1), count)
        picked = np.sort(rng.choice(count, size=keep, replace=False))
        selected.extend(group[int(i)] for i in picked)
    return selected


def main() -> None:
    from torch.utils.data import DataLoader

    for split in SPLITS:
        dataset = AUTSLKeypointDataset(split)
        print(f"{split}: {len(dataset)}")

    train_ds = AUTSLKeypointDataset("train")
    loader = DataLoader(train_ds, batch_size=32, shuffle=False, num_workers=0)
    tensors, _labels, _names = next(iter(loader))
    print(f"batch: {tuple(tensors.shape)}")


if __name__ == "__main__":
    main()
