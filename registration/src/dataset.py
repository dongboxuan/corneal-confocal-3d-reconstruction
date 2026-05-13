"""
Module: dataset.py
Description:
    Dataset for VoxelMorph training on CCM sequences.

    Each processed `.npz` file may contain:
    - `vol`: float32 array with shape (T, H, W)
    - `artifact_masks`: optional float32 array with shape (T, H, W)

    If `artifact_masks` is missing, the dataset falls back to all-zero masks.
"""

from __future__ import annotations

import glob
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class CCMDataset(Dataset):
    def __init__(
        self,
        data_dir,
        load_to_memory=True,
        min_frames=2,
        normalize=True,
        use_phase_correlation=False,
        frame_gap=5,
    ):
        self.load_to_memory = load_to_memory
        self.normalize = normalize
        self.min_frames = min_frames
        self.use_phase_correlation = use_phase_correlation
        self.frame_gap = frame_gap

        if self.use_phase_correlation:
            from models import phase_correlation_alignment

            self.phase_align = phase_correlation_alignment

        if not os.path.exists(data_dir):
            raise ValueError(f"Data directory does not exist: {data_dir}")

        self.file_list = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        if len(self.file_list) == 0:
            raise ValueError(f"No .npz files found in {data_dir}")

        self.data = []
        self.valid_indices = []

        print(f"Loading processed dataset files: {len(self.file_list)} found...")

        for idx, file_path in enumerate(self.file_list):
            try:
                sample = self._load_npz_entry(file_path)
            except Exception as exc:
                print(f"[WARN] Failed to load {file_path}: {exc}")
                continue

            required_frames = max(self.min_frames, self.frame_gap + 1)
            if sample["vol"].shape[0] < required_frames:
                print(
                    f"[WARN] Skip {file_path}: not enough frames "
                    f"({sample['vol'].shape[0]} < {required_frames})"
                )
                continue

            if self.load_to_memory:
                self.data.append(sample)
            else:
                self.data.append(file_path)
            self.valid_indices.append(idx)

        if len(self.data) == 0:
            raise ValueError("No valid processed dataset files were loaded.")

        self.total_pairs = 0
        if self.load_to_memory:
            for sample in self.data:
                self.total_pairs += sample["vol"].shape[0] - self.frame_gap
        else:
            for file_path in self.data:
                sample = self._load_npz_entry(file_path)
                self.total_pairs += sample["vol"].shape[0] - self.frame_gap

        print(
            f"Loaded {len(self.data)} sequences, total training pairs: {self.total_pairs}, "
            f"frame_gap={self.frame_gap}"
        )

        self.rng = np.random.RandomState()

    def _load_npz_entry(self, file_path):
        loaded = np.load(file_path)
        if "vol" not in loaded:
            raise ValueError("Missing required key: 'vol'")

        vol = loaded["vol"].astype(np.float32)
        if vol.ndim != 3:
            raise ValueError(f"`vol` must be 3D, got shape {vol.shape}")

        artifact_masks = loaded["artifact_masks"].astype(np.float32) if "artifact_masks" in loaded else None
        if artifact_masks is None:
            artifact_masks = np.zeros_like(vol, dtype=np.float32)
        elif artifact_masks.shape != vol.shape:
            raise ValueError(
                f"`artifact_masks` shape must match `vol`: {artifact_masks.shape} vs {vol.shape}"
            )

        if self.normalize and (vol.min() < -0.1 or vol.max() > 1.1):
            print(f"[WARN] Intensity range in {file_path} looks unusual: [{vol.min():.3f}, {vol.max():.3f}]")

        artifact_masks = (artifact_masks > 0.5).astype(np.float32)

        return {
            "vol": np.ascontiguousarray(vol),
            "artifact_masks": np.ascontiguousarray(artifact_masks),
        }

    @staticmethod
    def _apply_translation_to_mask(mask, shift_x, shift_y):
        h, w = mask.shape
        transform = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
        warped = cv2.warpAffine(
            mask.astype(np.float32),
            transform,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        return (warped > 0.5).astype(np.float32)

    def __len__(self):
        return self.total_pairs

    def __getitem__(self, idx):
        cumulative_pairs = 0
        vol_idx = 0
        frame_idx = self.frame_gap

        for i, sample in enumerate(self.data if self.load_to_memory else range(len(self.data))):
            if self.load_to_memory:
                num_pairs = sample["vol"].shape[0] - self.frame_gap
            else:
                loaded = self._load_npz_entry(self.data[i])
                num_pairs = loaded["vol"].shape[0] - self.frame_gap

            if cumulative_pairs + num_pairs > idx:
                vol_idx = i
                frame_idx = self.frame_gap + (idx - cumulative_pairs)
                break
            cumulative_pairs += num_pairs

        if self.load_to_memory:
            sample = self.data[vol_idx]
        else:
            sample = self._load_npz_entry(self.data[vol_idx])

        volume = sample["vol"]
        artifact_masks = sample["artifact_masks"]

        fixed_img = volume[frame_idx - self.frame_gap]
        moving_img = volume[frame_idx]
        fixed_artifact = artifact_masks[frame_idx - self.frame_gap]
        moving_artifact = artifact_masks[frame_idx]

        if self.use_phase_correlation:
            try:
                aligned_moving, (shift_x, shift_y) = self.phase_align(moving_img, fixed_img)
                moving_img = aligned_moving
                moving_artifact = self._apply_translation_to_mask(moving_artifact, shift_x, shift_y)
            except Exception as exc:
                print(f"[WARN] Phase correlation alignment failed: {exc}")

        mask_threshold = 0.01
        valid_moving = moving_img > mask_threshold
        valid_fixed = fixed_img > mask_threshold
        artifact_union = (moving_artifact > 0.5) | (fixed_artifact > 0.5)
        registration_mask = (valid_moving & valid_fixed & (~artifact_union)).astype(np.float32)

        fixed_img = np.ascontiguousarray(fixed_img[np.newaxis, ...])
        moving_img = np.ascontiguousarray(moving_img[np.newaxis, ...])
        registration_mask = np.ascontiguousarray(registration_mask[np.newaxis, ...])

        return (
            torch.from_numpy(moving_img),
            torch.from_numpy(fixed_img),
            torch.from_numpy(registration_mask),
        )
