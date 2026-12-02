"""Joint tensöründen kemik ve hareket kanallarını bellek içinde üretir."""

from __future__ import annotations

import numpy as np

from src.graph.topology_46 import NUM_NODES, build_edge_list

JOINT_CHANNELS = 4
BONE_CHANNELS = 3
MOTION_CHANNELS = 3
JBM_CHANNELS = JOINT_CHANNELS + BONE_CHANNELS + MOTION_CHANNELS


def _joint_ctv(joint: np.ndarray) -> np.ndarray:
    array = np.asarray(joint, dtype=np.float32)
    if array.ndim == 4 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 3 or array.shape[0] < 3 or array.shape[2] != NUM_NODES:
        raise ValueError(f"(C, T, {NUM_NODES}) bekleniyor, gelen={array.shape}")
    return array


def bone_vectors(joint: np.ndarray) -> np.ndarray:
    """Her hedef düğümde B = X_hedef - X_kaynak. Birden fazla bağ varsa ortalama. Köke 0."""
    array = _joint_ctv(joint)
    xyz = array[:3]
    bone = np.zeros_like(xyz, dtype=np.float32)
    counts = np.zeros(NUM_NODES, dtype=np.float32)
    for source, target in build_edge_list():
        bone[:, :, target] += xyz[:, :, target] - xyz[:, :, source]
        counts[target] += 1.0
    active = counts > 0
    bone[:, :, active] /= counts[active]
    return bone


def motion_vectors(joint: np.ndarray) -> np.ndarray:
    """M_t = X_{t+1} - X_t. Son kare 0."""
    array = _joint_ctv(joint)
    xyz = array[:3]
    motion = np.zeros_like(xyz, dtype=np.float32)
    if xyz.shape[1] > 1:
        motion[:, :-1, :] = xyz[:, 1:, :] - xyz[:, :-1, :]
    return motion


def joint_bone_motion(joint: np.ndarray) -> np.ndarray:
    """(4+3+3, T, V) float32. Girdi tensörü değiştirilmez."""
    array = _joint_ctv(joint)
    joint_part = array[:JOINT_CHANNELS]
    if joint_part.shape[0] < JOINT_CHANNELS:
        pad = np.zeros((JOINT_CHANNELS - joint_part.shape[0],) + joint_part.shape[1:], dtype=np.float32)
        joint_part = np.concatenate([joint_part, pad], axis=0)
    stacked = np.concatenate([joint_part, bone_vectors(array), motion_vectors(array)], axis=0)
    return np.ascontiguousarray(stacked, dtype=np.float32)
