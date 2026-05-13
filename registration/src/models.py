"""
Module: models.py
Description:
    Preprocessing helpers and VoxelMorph model factory for CCM registration.
"""

from __future__ import annotations

import os
import numpy as np
from typing import Optional

try:
    import cv2
except ImportError as exc:
    cv2 = None
    _cv2_import_error = exc
else:
    _cv2_import_error = None

import torch.nn as nn


# Force the portable package to use the PyTorch backend before importing voxelmorph.
os.environ.setdefault("VXM_BACKEND", "pytorch")
os.environ.setdefault("NEURITE_BACKEND", "pytorch")


def _require_cv2() -> None:
    if cv2 is None:
        raise ImportError("OpenCV is required for preprocessing helpers: pip install opencv-python") from _cv2_import_error


def compute_phase_correlation_shift(moving: np.ndarray, fixed: np.ndarray, mask: Optional[np.ndarray] = None) -> tuple[float, float]:
    """
    Estimate translation from `moving` to `fixed` using phase correlation.

    Returns:
        (shift_x, shift_y): translation in pixels. Positive values mean the moving
        image should be shifted right/down to align with the fixed image.
    """
    _require_cv2()

    moving_f32 = moving.astype(np.float32)
    fixed_f32 = fixed.astype(np.float32)

    if mask is not None:
        mask_f32 = (mask > 0.5).astype(np.float32)
        moving_f32 = moving_f32 * mask_f32
        fixed_f32 = fixed_f32 * mask_f32

    h, w = moving_f32.shape
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (shift_x, shift_y), _response = cv2.phaseCorrelate(moving_f32, fixed_f32, window)
    return float(shift_x), float(shift_y)


def phase_correlation_alignment(
    moving: np.ndarray,
    fixed: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, tuple[float, float]]:
    """
    Align `moving` to `fixed` using translation-only phase correlation.
    """
    _require_cv2()

    shift_x, shift_y = compute_phase_correlation_shift(moving, fixed, mask=mask)
    h, w = moving.shape
    transform_matrix = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)

    aligned_moving = cv2.warpAffine(
        moving.astype(np.float32),
        transform_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return aligned_moving, (shift_x, shift_y)


def sift_alignment(
    moving: np.ndarray,
    fixed: np.ndarray,
    max_features: int = 1000,
    good_match_ratio: float = 0.75,
    min_matches: int = 4,
    ransac_threshold: float = 5.0,
    use_relaxed_fallback: bool = True,
    max_scale: float = 1.25,
    min_scale: float = 0.75,
    max_rotation_deg: float = 15.0,
    enforce_transform_limits: bool = True,
    mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict]:
    """
    Align `moving` to `fixed` using SIFT + affine estimation.
    """
    _require_cv2()

    moving_uint8 = np.clip(moving * 255.0, 0, 255).astype(np.uint8)
    fixed_uint8 = np.clip(fixed * 255.0, 0, 255).astype(np.uint8)

    cv_mask_moving = None
    cv_mask_fixed = None
    if mask is not None:
        binary_mask = (mask > 0.5).astype(np.uint8)
        cv_mask_fixed = binary_mask * 255

    sift = cv2.SIFT_create(nfeatures=max_features)
    kp1, des1 = sift.detectAndCompute(moving_uint8, cv_mask_moving)
    kp2, des2 = sift.detectAndCompute(fixed_uint8, cv_mask_fixed)

    if des1 is None or des2 is None or len(kp1) < min_matches or len(kp2) < min_matches:
        raise ValueError(
            f"特征点不足: moving有{len(kp1) if kp1 else 0}个, "
            f"fixed有{len(kp2) if kp2 else 0}个 (至少需要{min_matches}个)"
        )

    flann = cv2.FlannBasedMatcher(
        dict(algorithm=1, trees=5),
        dict(checks=50),
    )
    matches = flann.knnMatch(des1, des2, k=2)

    def _filter_matches(ratio: float) -> list:
        kept = []
        for match_pair in matches:
            if len(match_pair) != 2:
                continue
            m, n = match_pair
            if m.distance < ratio * n.distance:
                kept.append(m)
        return kept

    good_matches = _filter_matches(good_match_ratio)
    relaxed_attempts: list[str] = []

    if len(good_matches) < min_matches and use_relaxed_fallback:
        relaxed_ratio = min(0.85, good_match_ratio + 0.1)
        good_matches = _filter_matches(relaxed_ratio)
        if len(good_matches) >= min_matches:
            relaxed_attempts.append(f"放宽Lowe's ratio: {good_match_ratio:.2f}->{relaxed_ratio:.2f}")

        if len(good_matches) < min_matches:
            relaxed_ratio = 0.95
            good_matches = _filter_matches(relaxed_ratio)
            if len(good_matches) >= min_matches:
                relaxed_attempts.append(f"进一步放宽ratio到{relaxed_ratio:.2f}")

    if len(good_matches) < min_matches:
        raise ValueError(f"好的匹配点不足: 只有{len(good_matches)}个 (至少需要{min_matches}个)")

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    transform_matrix, inlier_mask = cv2.estimateAffinePartial2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_threshold,
    )

    if transform_matrix is None:
        raise ValueError("无法估计变换矩阵")

    a, b, tx = transform_matrix[0]
    c, d, ty = transform_matrix[1]
    scale_x = float(np.sqrt(a**2 + c**2))
    scale_y = float(np.sqrt(b**2 + d**2))
    avg_scale = (scale_x + scale_y) / 2.0
    rotation_deg = float(np.degrees(np.arctan2(c, a)))

    if enforce_transform_limits:
        transform_warnings: list[str] = []
        transform_valid = True

        if avg_scale > max_scale:
            transform_warnings.append(f"缩放过大: {avg_scale:.2f}x (最大{max_scale}x)")
            transform_valid = False
        elif avg_scale < min_scale:
            transform_warnings.append(f"缩放过小: {avg_scale:.2f}x (最小{min_scale}x)")
            transform_valid = False

        if abs(rotation_deg) > max_rotation_deg:
            transform_warnings.append(f"旋转过大: {rotation_deg:.1f}度 (最大±{max_rotation_deg}度)")
            transform_valid = False

        scale_diff_ratio = abs(scale_x - scale_y) / max(scale_x, scale_y)
        if scale_diff_ratio > 0.3:
            transform_warnings.append(f"剪切变形过大: x={scale_x:.2f}, y={scale_y:.2f}")
            transform_valid = False

        if not transform_valid:
            raise ValueError(
                "变换矩阵不合理: "
                + "; ".join(transform_warnings)
                + "。建议使用相位相关预处理或调整SIFT参数。"
            )

    h, w = moving.shape
    aligned_moving = cv2.warpAffine(
        moving.astype(np.float32),
        transform_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )

    inliers = int(np.sum(inlier_mask)) if inlier_mask is not None else len(good_matches)
    return aligned_moving, {
        "transform_matrix": transform_matrix,
        "num_features_moving": len(kp1),
        "num_features_fixed": len(kp2),
        "num_matches": len(good_matches),
        "num_inliers": inliers,
        "relaxed": f" [已放宽: {', '.join(relaxed_attempts)}]" if relaxed_attempts else None,
        "scale": avg_scale,
        "rotation_deg": rotation_deg,
        "translation": (float(tx), float(ty)),
    }


def apply_preprocessing(
    moving: np.ndarray,
    fixed: np.ndarray,
    method: str = "phase_correlation",
    fallback_to_phase_correlation: bool = True,
    mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict]:
    """
    Unified preprocessing interface.
    """
    if method == "none":
        return moving, {"method": "none", "message": "无预处理"}

    if method == "phase_correlation":
        try:
            aligned_moving, (shift_x, shift_y) = phase_correlation_alignment(moving, fixed, mask=mask)
            return aligned_moving, {
                "method": "phase_correlation",
                "shift_x": shift_x,
                "shift_y": shift_y,
                "message": f"位移: ({shift_x:.2f}, {shift_y:.2f}) 像素",
            }
        except Exception as exc:
            raise RuntimeError(f"相位相关失败: {exc}") from exc

    if method == "sift":
        try:
            aligned_moving, sift_info = sift_alignment(moving, fixed, mask=mask)
            message = (
                f"匹配: {sift_info['num_inliers']}/{sift_info['num_matches']} inliers, "
                f"缩放: {sift_info['scale']:.2f}x, 旋转: {sift_info['rotation_deg']:.1f}度"
            )
            if sift_info.get("relaxed"):
                message += sift_info["relaxed"]
            return aligned_moving, {
                "method": "sift",
                **sift_info,
                "message": message,
            }
        except Exception as exc:
            error_msg = str(exc)
            if fallback_to_phase_correlation and (
                "变换矩阵不合理" in error_msg or "好的匹配点不足" in error_msg or "特征点不足" in error_msg
            ):
                print(f"  Warning: SIFT失败 ({error_msg.split('。')[0]})，降级使用相位相关")
                try:
                    aligned_moving, (shift_x, shift_y) = phase_correlation_alignment(moving, fixed, mask=mask)
                    return aligned_moving, {
                        "method": "phase_correlation (fallback from sift)",
                        "shift_x": shift_x,
                        "shift_y": shift_y,
                        "message": f"位移: ({shift_x:.2f}, {shift_y:.2f}) 像素 [SIFT降级]",
                        "sift_error": error_msg,
                    }
                except Exception as fallback_error:
                    raise RuntimeError(
                        f"SIFT配准失败: {error_msg}；相位相关降级也失败: {fallback_error}"
                    ) from fallback_error
            raise RuntimeError(f"SIFT配准失败: {error_msg}") from exc

    raise ValueError(f"未知的预处理方法: {method}. 支持: 'none', 'phase_correlation', 'sift'")


def get_vxm_model(img_size: int = 512, int_steps: int = 7):
    """
    Build a VoxelMorph registration model using the PyTorch backend.
    """
    import voxelmorph as vxm

    enc_nf = [16, 32, 32, 32, 32]
    dec_nf = [32, 32, 32, 32, 32, 16, 16]

    model = vxm.networks.VxmDense(
        inshape=(img_size, img_size),
        nb_unet_features=[enc_nf, dec_nf],
        int_steps=int_steps,
        int_downsize=1,
    )

    if hasattr(model, "flow"):
        nn.init.normal_(model.flow.weight, mean=0.0, std=0.01)
        if model.flow.bias is not None:
            nn.init.zeros_(model.flow.bias)
        print("Flow layer reinitialized: weight_std=0.01")

    return model
