from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
from typing import Dict, List, Optional, Tuple, Union

os.environ.setdefault("VXM_BACKEND", "pytorch")
os.environ.setdefault("NEURITE_BACKEND", "pytorch")

import cv2
import numpy as np
import torch
from PIL import Image

import run_dynamic_window_partition_test as partition


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(SCRIPT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def load_module(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_template_index(raw_value: str) -> Union[str, int]:
    lowered = raw_value.lower()
    if lowered in {"first", "middle", "last"}:
        return lowered
    if raw_value.isdigit():
        return int(raw_value)
    raise ValueError("template-index must be one of: first, middle, last, or an integer")


def parse_int_list(raw_values: Optional[List[str]]) -> List[int]:
    if not raw_values:
        return []
    parsed: List[int] = []
    for raw_value in raw_values:
        for part in raw_value.split(","):
            stripped = part.strip()
            if not stripped:
                continue
            parsed.append(int(stripped))
    return sorted(set(parsed))


def apply_forced_window_boundaries(
    *,
    windows: List[Tuple[int, int]],
    forced_boundaries: List[int],
    start_idx: int,
    end_idx: int,
) -> List[Tuple[int, int]]:
    """Split windows at mandatory frame edges. Boundary 60 means 60|61."""
    valid_boundaries = sorted({edge for edge in forced_boundaries if start_idx <= edge < end_idx})
    if not valid_boundaries:
        return windows

    refined_windows: List[Tuple[int, int]] = []
    for window_start, window_end in windows:
        cuts = [edge for edge in valid_boundaries if window_start <= edge < window_end]
        current_start = window_start
        for cut in cuts:
            refined_windows.append((current_start, cut))
            current_start = cut + 1
        refined_windows.append((current_start, window_end))

    return [(window_start, window_end) for window_start, window_end in refined_windows if window_start <= window_end]


def ensure_clean_dir(dir_path: str) -> None:
    os.makedirs(dir_path, exist_ok=True)
    for old_file in os.listdir(dir_path):
        old_path = os.path.join(dir_path, old_file)
        if os.path.isfile(old_path):
            os.remove(old_path)
        elif os.path.isdir(old_path):
            shutil.rmtree(old_path)


def save_image_uint8(image: np.ndarray, output_path: str) -> None:
    image_uint8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(image_uint8).save(output_path)


def warp_image_to_anchor(image: np.ndarray, transform_3x3: np.ndarray) -> np.ndarray:
    height, width = image.shape
    warped = cv2.warpAffine(
        image.astype(np.float32),
        transform_3x3[:2, :],
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return warped.astype(np.float32)


def make_translation(tx: float, ty: float) -> np.ndarray:
    matrix = np.eye(3, dtype=np.float32)
    matrix[0, 2] = float(tx)
    matrix[1, 2] = float(ty)
    return matrix


def compute_expanded_canvas_info(
    *,
    border_totals: Dict[str, float],
    base_size: int,
    extra_padding: int,
) -> Dict[str, object]:
    left = int(math.ceil(float(border_totals["left"]))) + extra_padding
    right = int(math.ceil(float(border_totals["right"]))) + extra_padding
    top = int(math.ceil(float(border_totals["top"]))) + extra_padding
    bottom = int(math.ceil(float(border_totals["bottom"]))) + extra_padding

    return {
        "base_size": base_size,
        "extra_padding": extra_padding,
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "offset_x": left,
        "offset_y": top,
        "width": base_size + left + right,
        "height": base_size + top + bottom,
    }


def warp_image_to_expanded_canvas(
    image: np.ndarray,
    transform_3x3: np.ndarray,
    canvas_info: Dict[str, object],
) -> np.ndarray:
    canvas_transform = make_translation(float(canvas_info["offset_x"]), float(canvas_info["offset_y"])) @ transform_3x3
    warped = cv2.warpAffine(
        image.astype(np.float32),
        canvas_transform[:2, :],
        (int(canvas_info["width"]), int(canvas_info["height"])),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return warped.astype(np.float32)


def compute_canvas_geometry(
    transform_3x3: np.ndarray,
    canvas_info: Dict[str, object],
    base_size: int,
) -> Dict[str, object]:
    canvas_transform = make_translation(float(canvas_info["offset_x"]), float(canvas_info["offset_y"])) @ transform_3x3
    corners = partition.transform_corners(canvas_transform, base_size, base_size)
    center = canvas_transform @ np.array([base_size / 2.0, base_size / 2.0, 1.0], dtype=np.float32)
    return {
        "canvas_transform": canvas_transform.tolist(),
        "canvas_center_x": float(center[0]),
        "canvas_center_y": float(center[1]),
        "canvas_bbox_min_x": float(np.min(corners[:, 0])),
        "canvas_bbox_max_x": float(np.max(corners[:, 0])),
        "canvas_bbox_min_y": float(np.min(corners[:, 1])),
        "canvas_bbox_max_y": float(np.max(corners[:, 1])),
    }


def clamp_roi_origin(origin: int, canvas_size: int, roi_size: int) -> int:
    if canvas_size <= roi_size:
        return 0
    return max(0, min(origin, canvas_size - roi_size))


def crop_roi(image: np.ndarray, roi: Dict[str, int]) -> np.ndarray:
    x0 = int(roi["x"])
    y0 = int(roi["y"])
    size = int(roi["size"])
    return image[y0 : y0 + size, x0 : x0 + size]


def paste_roi_on_canvas(
    roi_image: np.ndarray,
    roi: Dict[str, int],
    canvas_info: Dict[str, object],
) -> np.ndarray:
    canvas = np.zeros((int(canvas_info["height"]), int(canvas_info["width"])), dtype=roi_image.dtype)
    x0 = int(roi["x"])
    y0 = int(roi["y"])
    size = int(roi["size"])
    canvas[y0 : y0 + size, x0 : x0 + size] = roi_image[:size, :size]
    return canvas


def compute_global_coarse_registration(
    *,
    image_paths: List[str],
    start_idx: int,
    preprocess_method: str,
    anchor_mode: str,
    translation_weight: float,
    rotation_weight: float,
    scale_weight: float,
    fallback_penalty: float,
    zero_coarse_edges: Optional[List[int]] = None,
) -> Dict[str, object]:
    num_frames = len(image_paths)
    anchor_local_idx = partition.choose_anchor_index(num_frames, anchor_mode)
    anchor_global_idx = start_idx + anchor_local_idx

    images = [partition.read_image_512(path) for path in image_paths]
    edge_records: List[Dict[str, object]] = []
    edge_scores: Dict[int, float] = {}
    forward_transforms: Dict[int, np.ndarray] = {}
    zero_coarse_edge_set = set(zero_coarse_edges or [])

    for local_idx in range(num_frames - 1):
        global_left_idx = start_idx + local_idx
        global_right_idx = global_left_idx + 1
        moving = images[local_idx]
        fixed = images[local_idx + 1]
        mask = ((moving > 0.01) | (fixed > 0.01)).astype(np.float32)

        try:
            _aligned, preproc_info = partition.apply_preprocessing(
                moving,
                fixed,
                method=preprocess_method,
                fallback_to_phase_correlation=True,
                mask=mask,
            )
        except RuntimeError as exc:
            print(f"  Warning: forced phase-correlation fallback on edge {global_left_idx}->{global_right_idx}: {exc}")
            _aligned, preproc_info = partition.apply_preprocessing(
                moving,
                fixed,
                method="phase_correlation",
                fallback_to_phase_correlation=False,
                mask=mask,
            )
            preproc_info["method"] = "phase_correlation (forced fallback after sift error)"
            preproc_info["sift_error"] = str(exc)

        raw_transform_3x3 = partition.to_homogeneous(partition.extract_transform_matrix(preproc_info))
        transform_3x3 = raw_transform_3x3
        override_info = None
        if global_left_idx in zero_coarse_edge_set:
            transform_3x3 = np.eye(3, dtype=np.float32)
            override_info = {
                "type": "identity_zeroed_edge",
                "reason": "--zero-coarse-edges",
                "raw_transform_matrix": raw_transform_3x3.tolist(),
            }

        forward_transforms[global_left_idx] = transform_3x3

        score = partition.compute_edge_score(
            preproc_info,
            translation_weight=translation_weight,
            rotation_weight=rotation_weight,
            scale_weight=scale_weight,
            fallback_penalty=fallback_penalty,
        )
        edge_scores[global_left_idx] = score

        edge_records.append(
            {
                "edge": f"{global_left_idx}->{global_right_idx}",
                "left_frame": global_left_idx,
                "right_frame": global_right_idx,
                "method": preproc_info.get("method", preprocess_method),
                "score": score,
                "transform_matrix": transform_3x3.tolist(),
                "raw_transform_matrix": raw_transform_3x3.tolist(),
                "override": override_info,
                "preproc_info": partition.to_json_safe(preproc_info),
            }
        )

    cumulative_transforms: Dict[int, np.ndarray] = {anchor_global_idx: np.eye(3, dtype=np.float32)}

    for global_idx in range(anchor_global_idx - 1, start_idx - 1, -1):
        cumulative_transforms[global_idx] = cumulative_transforms[global_idx + 1] @ forward_transforms[global_idx]

    end_idx = start_idx + num_frames - 1
    for global_idx in range(anchor_global_idx + 1, end_idx + 1):
        inverse_transform = np.linalg.inv(forward_transforms[global_idx - 1])
        cumulative_transforms[global_idx] = cumulative_transforms[global_idx - 1] @ inverse_transform

    frame_records: List[Dict[str, object]] = []
    border_totals = {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0}
    for global_idx in range(start_idx, end_idx + 1):
        transform = cumulative_transforms[global_idx]
        border_info = partition.compute_border_requirements(transform, partition.MODEL_INPUT_SIZE, partition.MODEL_INPUT_SIZE)
        tx = float(transform[0, 2])
        ty = float(transform[1, 2])
        displacement = float(np.sqrt(tx * tx + ty * ty))
        for key in border_totals:
            border_totals[key] = max(border_totals[key], border_info[key])
        frame_records.append(
            {
                "frame": global_idx,
                "source_path": image_paths[global_idx - start_idx],
                "cumulative_transform": transform.tolist(),
                "translation_x": tx,
                "translation_y": ty,
                "translation_magnitude": displacement,
                "border_requirements": border_info,
            }
        )

    return {
        "anchor_frame": anchor_global_idx,
        "edge_records": edge_records,
        "edge_scores": edge_scores,
        "frame_records": frame_records,
        "cumulative_transforms": cumulative_transforms,
        "border_totals": border_totals,
        "image_paths": image_paths,
    }


def build_dynamic_windows_from_scores(
    *,
    start_idx: int,
    end_idx: int,
    edge_scores: Dict[int, float],
    target_window_size: int,
    min_window_size: int,
    max_window_size: int,
    distance_penalty: float,
    hard_cut_percentile: float,
    hard_cut_bonus: float,
) -> Tuple[List[Tuple[int, int]], float]:
    score_values = np.array(list(edge_scores.values()), dtype=np.float32)
    hard_cut_threshold = float(np.percentile(score_values, hard_cut_percentile)) if len(score_values) else 0.0

    windows: List[Tuple[int, int]] = []
    current_start = start_idx

    while current_start <= end_idx:
        remaining = end_idx - current_start + 1
        if remaining <= max_window_size:
            windows.append((current_start, end_idx))
            break

        candidate_end_min = current_start + min_window_size - 1
        candidate_end_max = min(current_start + max_window_size - 1, end_idx - 1)
        best_end = None
        best_score = -float("inf")

        for candidate_end in range(candidate_end_min, candidate_end_max + 1):
            tail_remaining = end_idx - candidate_end
            if 0 < tail_remaining < min_window_size:
                continue

            size = candidate_end - current_start + 1
            edge_score = edge_scores.get(candidate_end, 0.0)
            score = edge_score - distance_penalty * abs(size - target_window_size)
            if edge_score >= hard_cut_threshold:
                score += hard_cut_bonus
            if score > best_score:
                best_score = score
                best_end = candidate_end

        if best_end is None:
            best_end = candidate_end_max

        windows.append((current_start, best_end))
        current_start = best_end + 1

    return windows, hard_cut_threshold


def score_cut_candidate(
    *,
    edge_idx: int,
    window_size: int,
    edge_scores: Dict[int, float],
    target_window_size: int,
    distance_penalty: float,
    hard_cut_threshold: float,
    hard_cut_bonus: float,
) -> float:
    score = float(edge_scores.get(edge_idx, 0.0))
    score -= distance_penalty * abs(window_size - target_window_size)
    if float(edge_scores.get(edge_idx, 0.0)) >= hard_cut_threshold:
        score += hard_cut_bonus
    return score


def choose_best_right_cut(
    *,
    current_start: int,
    end_idx: int,
    edge_scores: Dict[int, float],
    target_window_size: int,
    min_window_size: int,
    max_window_size: int,
    distance_penalty: float,
    hard_cut_threshold: float,
    hard_cut_bonus: float,
) -> int:
    remaining = end_idx - current_start + 1
    if remaining <= max_window_size:
        return end_idx

    candidate_end_min = current_start + min_window_size - 1
    candidate_end_max = min(current_start + max_window_size - 1, end_idx - 1)
    best_end = candidate_end_min
    best_score = -float("inf")

    for candidate_end in range(candidate_end_min, candidate_end_max + 1):
        tail_remaining = end_idx - candidate_end
        if 0 < tail_remaining < min_window_size:
            continue
        size = candidate_end - current_start + 1
        score = score_cut_candidate(
            edge_idx=candidate_end,
            window_size=size,
            edge_scores=edge_scores,
            target_window_size=target_window_size,
            distance_penalty=distance_penalty,
            hard_cut_threshold=hard_cut_threshold,
            hard_cut_bonus=hard_cut_bonus,
        )
        if score > best_score:
            best_score = score
            best_end = candidate_end
    return best_end


def choose_best_left_cut(
    *,
    start_idx: int,
    current_end: int,
    edge_scores: Dict[int, float],
    target_window_size: int,
    min_window_size: int,
    max_window_size: int,
    distance_penalty: float,
    hard_cut_threshold: float,
    hard_cut_bonus: float,
) -> int:
    remaining = current_end - start_idx + 1
    if remaining <= max_window_size:
        return start_idx

    candidate_start_min = max(start_idx + min_window_size, current_end - max_window_size + 1)
    candidate_start_max = current_end - min_window_size + 1
    best_start = candidate_start_max
    best_score = -float("inf")

    for candidate_start in range(candidate_start_min, candidate_start_max + 1):
        head_remaining = candidate_start - start_idx
        if 0 < head_remaining < min_window_size:
            continue
        cut_edge = candidate_start - 1
        size = current_end - candidate_start + 1
        score = score_cut_candidate(
            edge_idx=cut_edge,
            window_size=size,
            edge_scores=edge_scores,
            target_window_size=target_window_size,
            distance_penalty=distance_penalty,
            hard_cut_threshold=hard_cut_threshold,
            hard_cut_bonus=hard_cut_bonus,
        )
        if score > best_score:
            best_score = score
            best_start = candidate_start
    return best_start


def build_center_out_dynamic_windows_from_scores(
    *,
    start_idx: int,
    end_idx: int,
    center_idx: int,
    edge_scores: Dict[int, float],
    target_window_size: int,
    min_window_size: int,
    max_window_size: int,
    distance_penalty: float,
    hard_cut_percentile: float,
    hard_cut_bonus: float,
) -> Tuple[List[Tuple[int, int]], float]:
    score_values = np.array(list(edge_scores.values()), dtype=np.float32)
    hard_cut_threshold = float(np.percentile(score_values, hard_cut_percentile)) if len(score_values) else 0.0

    if not (start_idx <= center_idx <= end_idx):
        raise ValueError("center_idx must be within start_idx..end_idx")

    half_left = (target_window_size - 1) // 2
    center_start_seed = max(start_idx, center_idx - half_left)
    center_end_seed = min(end_idx, center_start_seed + target_window_size - 1)
    center_start_seed = max(start_idx, center_end_seed - target_window_size + 1)

    center_start = choose_best_left_cut(
        start_idx=start_idx,
        current_end=center_end_seed,
        edge_scores=edge_scores,
        target_window_size=center_end_seed - center_start_seed + 1,
        min_window_size=max(1, center_end_seed - center_idx + 1),
        max_window_size=min(max_window_size, center_end_seed - start_idx + 1),
        distance_penalty=distance_penalty,
        hard_cut_threshold=hard_cut_threshold,
        hard_cut_bonus=hard_cut_bonus,
    )
    if center_start > center_idx:
        center_start = center_start_seed

    center_end = choose_best_right_cut(
        current_start=center_start,
        end_idx=end_idx,
        edge_scores=edge_scores,
        target_window_size=target_window_size,
        min_window_size=max(min_window_size, center_idx - center_start + 1),
        max_window_size=max_window_size,
        distance_penalty=distance_penalty,
        hard_cut_threshold=hard_cut_threshold,
        hard_cut_bonus=hard_cut_bonus,
    )
    if center_end < center_idx:
        center_end = center_end_seed

    left_windows: List[Tuple[int, int]] = []
    current_end = center_start - 1
    while current_end >= start_idx:
        window_start = choose_best_left_cut(
            start_idx=start_idx,
            current_end=current_end,
            edge_scores=edge_scores,
            target_window_size=target_window_size,
            min_window_size=min_window_size,
            max_window_size=max_window_size,
            distance_penalty=distance_penalty,
            hard_cut_threshold=hard_cut_threshold,
            hard_cut_bonus=hard_cut_bonus,
        )
        left_windows.append((window_start, current_end))
        current_end = window_start - 1

    right_windows: List[Tuple[int, int]] = []
    current_start = center_end + 1
    while current_start <= end_idx:
        window_end = choose_best_right_cut(
            current_start=current_start,
            end_idx=end_idx,
            edge_scores=edge_scores,
            target_window_size=target_window_size,
            min_window_size=min_window_size,
            max_window_size=max_window_size,
            distance_penalty=distance_penalty,
            hard_cut_threshold=hard_cut_threshold,
            hard_cut_bonus=hard_cut_bonus,
        )
        right_windows.append((current_start, window_end))
        current_start = window_end + 1

    return list(reversed(left_windows)) + [(center_start, center_end)] + right_windows, hard_cut_threshold


def save_global_coarse_images(
    *,
    coarse_dir: str,
    frame_records: List[Dict[str, object]],
    cumulative_transforms: Dict[int, np.ndarray],
    canvas_info: Optional[Dict[str, object]] = None,
) -> None:
    ensure_clean_dir(coarse_dir)
    for frame_record in frame_records:
        global_idx = int(frame_record["frame"])
        image_path = str(frame_record["source_path"])
        image = partition.read_image_512(image_path)
        transform = cumulative_transforms[global_idx]
        if canvas_info is None:
            warped = warp_image_to_anchor(image, transform)
        else:
            warped = warp_image_to_expanded_canvas(image, transform, canvas_info)
        output_path = os.path.join(coarse_dir, f"registered_{global_idx:03d}.png")
        save_image_uint8(warped, output_path)


def copy_window_results_to_final(
    *,
    window_registered_dir: str,
    final_registered_dir: str,
    global_start_idx: int,
) -> List[str]:
    copied_files: List[str] = []
    registered_filenames = sorted(
        [name for name in os.listdir(window_registered_dir) if name.lower().startswith("registered_")]
    )
    for offset, filename in enumerate(registered_filenames):
        if not filename.lower().startswith("registered_"):
            continue
        src_path = os.path.join(window_registered_dir, filename)
        dst_name = f"registered_{global_start_idx + offset:03d}.png"
        dst_path = os.path.join(final_registered_dir, dst_name)
        if os.path.exists(dst_path):
            raise RuntimeError(f"Duplicate final output frame detected: {dst_path}")
        shutil.copy2(src_path, dst_path)
        copied_files.append(dst_path)
    return copied_files


def prepare_window_input_dir(
    *,
    coarse_dir: str,
    window_start: int,
    window_end: int,
    window_input_dir: str,
) -> None:
    ensure_clean_dir(window_input_dir)
    for offset, global_idx in enumerate(range(window_start, window_end + 1), start=1):
        src_path = os.path.join(coarse_dir, f"registered_{global_idx:03d}.png")
        if not os.path.exists(src_path):
            raise RuntimeError(f"Missing coarse-registered frame: {src_path}")
        dst_path = os.path.join(window_input_dir, f"registered_{offset:03d}.png")
        shutil.copy2(src_path, dst_path)


def choose_window_roi(
    *,
    window_start: int,
    window_end: int,
    frame_records_by_idx: Dict[int, Dict[str, object]],
    canvas_info: Dict[str, object],
    roi_size: int,
) -> Dict[str, int]:
    center_idx = (window_start + window_end) // 2
    center_record = frame_records_by_idx[center_idx]
    center_x = float(center_record["canvas_center_x"])
    center_y = float(center_record["canvas_center_y"])
    raw_x = int(round(center_x - roi_size / 2.0))
    raw_y = int(round(center_y - roi_size / 2.0))
    x = clamp_roi_origin(raw_x, int(canvas_info["width"]), roi_size)
    y = clamp_roi_origin(raw_y, int(canvas_info["height"]), roi_size)
    return {
        "x": x,
        "y": y,
        "size": roi_size,
        "selection_mode": "center_frame",
        "center_frame": center_idx,
        "requested_center_x": int(round(center_x)),
        "requested_center_y": int(round(center_y)),
    }


def choose_content_optimal_window_roi(
    *,
    coarse_dir: str,
    window_start: int,
    window_end: int,
    frame_records_by_idx: Dict[int, Dict[str, object]],
    canvas_info: Dict[str, object],
    roi_size: int,
    intensity_threshold: float = 1.0 / 255.0,
) -> Dict[str, int]:
    height = int(canvas_info["height"])
    width = int(canvas_info["width"])
    if height < roi_size or width < roi_size:
        raise ValueError("Expanded canvas must be at least as large as roi_size")

    weight_map = np.zeros((height, width), dtype=np.float32)
    valid_pixels_total = 0
    for global_idx in range(window_start, window_end + 1):
        src_path = os.path.join(coarse_dir, f"registered_{global_idx:03d}.png")
        if not os.path.exists(src_path):
            raise RuntimeError(f"Missing expanded coarse-registered frame: {src_path}")
        image = np.array(Image.open(src_path).convert("L")).astype(np.float32)
        if image.max() > 1.0:
            image /= 255.0
        mask = image > intensity_threshold
        valid_pixels_total += int(np.count_nonzero(mask))
        weight_map += mask.astype(np.float32)

    integral = np.pad(weight_map, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    window_sums = (
        integral[roi_size:, roi_size:]
        - integral[:-roi_size, roi_size:]
        - integral[roi_size:, :-roi_size]
        + integral[:-roi_size, :-roi_size]
    )
    best_y, best_x = np.unravel_index(int(np.argmax(window_sums)), window_sums.shape)
    best_weight = float(window_sums[best_y, best_x])

    center_idx = (window_start + window_end) // 2
    center_record = frame_records_by_idx[center_idx]
    center_x = float(center_record["canvas_center_x"])
    center_y = float(center_record["canvas_center_y"])

    return {
        "x": int(best_x),
        "y": int(best_y),
        "size": roi_size,
        "selection_mode": "content_optimal",
        "center_frame": center_idx,
        "requested_center_x": int(round(center_x)),
        "requested_center_y": int(round(center_y)),
        "valid_pixels_total": valid_pixels_total,
        "best_weight_sum": best_weight,
        "best_weight_fraction": 1.0 if valid_pixels_total == 0 else float(best_weight / valid_pixels_total),
        "intensity_threshold": intensity_threshold,
    }


def compute_roi_coverage(
    *,
    window_start: int,
    window_end: int,
    frame_records_by_idx: Dict[int, Dict[str, object]],
    roi: Dict[str, int],
) -> Dict[str, object]:
    roi_x0 = float(roi["x"])
    roi_y0 = float(roi["y"])
    roi_x1 = roi_x0 + float(roi["size"])
    roi_y1 = roi_y0 + float(roi["size"])
    uncovered_frames: List[Dict[str, object]] = []

    for global_idx in range(window_start, window_end + 1):
        record = frame_records_by_idx[global_idx]
        min_x = float(record["canvas_bbox_min_x"])
        max_x = float(record["canvas_bbox_max_x"])
        min_y = float(record["canvas_bbox_min_y"])
        max_y = float(record["canvas_bbox_max_y"])
        missing_left = max(0.0, roi_x0 - min_x)
        missing_right = max(0.0, max_x - roi_x1)
        missing_top = max(0.0, roi_y0 - min_y)
        missing_bottom = max(0.0, max_y - roi_y1)
        if max(missing_left, missing_right, missing_top, missing_bottom) > 0.5:
            uncovered_frames.append(
                {
                    "frame": global_idx,
                    "missing_left": missing_left,
                    "missing_right": missing_right,
                    "missing_top": missing_top,
                    "missing_bottom": missing_bottom,
                }
            )

    return {
        "fully_covers_frame_bboxes": len(uncovered_frames) == 0,
        "uncovered_frame_count": len(uncovered_frames),
        "uncovered_frames": uncovered_frames,
    }


def compute_roi_content_coverage(
    *,
    coarse_dir: str,
    window_start: int,
    window_end: int,
    roi: Dict[str, int],
    intensity_threshold: float = 1.0 / 255.0,
) -> Dict[str, object]:
    frame_coverages: List[Dict[str, object]] = []
    fractions: List[float] = []

    for global_idx in range(window_start, window_end + 1):
        src_path = os.path.join(coarse_dir, f"registered_{global_idx:03d}.png")
        if not os.path.exists(src_path):
            raise RuntimeError(f"Missing expanded coarse-registered frame: {src_path}")
        image = np.array(Image.open(src_path).convert("L")).astype(np.float32)
        if image.max() > 1.0:
            image /= 255.0

        valid_total = int(np.count_nonzero(image > intensity_threshold))
        roi_image = crop_roi(image, roi)
        valid_inside = int(np.count_nonzero(roi_image > intensity_threshold))
        fraction = 1.0 if valid_total == 0 else float(valid_inside / valid_total)
        fractions.append(fraction)
        frame_coverages.append(
            {
                "frame": global_idx,
                "valid_pixels_total": valid_total,
                "valid_pixels_inside_roi": valid_inside,
                "fraction_inside_roi": fraction,
            }
        )

    return {
        "threshold": intensity_threshold,
        "min_fraction_inside_roi": float(min(fractions)) if fractions else 1.0,
        "mean_fraction_inside_roi": float(np.mean(fractions)) if fractions else 1.0,
        "frame_coverages": frame_coverages,
    }


def choose_roi_for_window(
    *,
    coarse_dir: str,
    window_start: int,
    window_end: int,
    frame_records_by_idx: Dict[int, Dict[str, object]],
    canvas_info: Dict[str, object],
    roi_size: int,
    roi_selection_mode: str,
) -> Dict[str, int]:
    if roi_selection_mode == "content_optimal":
        return choose_content_optimal_window_roi(
            coarse_dir=coarse_dir,
            window_start=window_start,
            window_end=window_end,
            frame_records_by_idx=frame_records_by_idx,
            canvas_info=canvas_info,
            roi_size=roi_size,
        )
    return choose_window_roi(
        window_start=window_start,
        window_end=window_end,
        frame_records_by_idx=frame_records_by_idx,
        canvas_info=canvas_info,
        roi_size=roi_size,
    )


def find_content_coverage_split_edge(
    *,
    content_coverage: Dict[str, object],
    window_start: int,
    window_end: int,
    edge_scores: Dict[int, float],
    min_window_size: int,
    coverage_threshold: float,
) -> Optional[int]:
    frame_coverages = content_coverage.get("frame_coverages", [])
    if not isinstance(frame_coverages, list) or not frame_coverages:
        return None

    low_frames = [
        int(record["frame"])
        for record in frame_coverages
        if float(record.get("fraction_inside_roi", 1.0)) < coverage_threshold
    ]
    min_edge = window_start + min_window_size - 1
    max_edge = window_end - min_window_size
    if min_edge > max_edge:
        return None

    candidate_edges = set()
    sorted_low = sorted(low_frames)
    for prev_frame, next_frame in zip(sorted_low, sorted_low[1:]):
        if next_frame != prev_frame + 1:
            candidate_edges.add(prev_frame)
    if sorted_low:
        first_low = sorted_low[0]
        last_low = sorted_low[-1]
        if first_low > window_start:
            candidate_edges.add(first_low - 1)
        if last_low < window_end:
            candidate_edges.add(last_low)

    valid_candidates = [edge for edge in candidate_edges if min_edge <= edge <= max_edge]
    if valid_candidates:
        return max(valid_candidates, key=lambda edge: edge_scores.get(edge, 0.0))

    valid_edges = list(range(min_edge, max_edge + 1))
    if not valid_edges:
        return None
    return max(valid_edges, key=lambda edge: edge_scores.get(edge, 0.0))


def refine_windows_by_roi_content_coverage(
    *,
    windows: List[Tuple[int, int]],
    coarse_dir: str,
    frame_records_by_idx: Dict[int, Dict[str, object]],
    canvas_info: Dict[str, object],
    roi_size: int,
    roi_selection_mode: str,
    edge_scores: Dict[int, float],
    min_split_window_size: int,
    coverage_threshold: float,
) -> Tuple[List[Tuple[int, int]], List[Dict[str, object]]]:
    refined_windows: List[Tuple[int, int]] = []
    refinement_records: List[Dict[str, object]] = []
    pending_windows = list(windows)

    while pending_windows:
        window_start, window_end = pending_windows.pop(0)
        roi = choose_roi_for_window(
            coarse_dir=coarse_dir,
            window_start=window_start,
            window_end=window_end,
            frame_records_by_idx=frame_records_by_idx,
            canvas_info=canvas_info,
            roi_size=roi_size,
            roi_selection_mode=roi_selection_mode,
        )
        content_coverage = compute_roi_content_coverage(
            coarse_dir=coarse_dir,
            window_start=window_start,
            window_end=window_end,
            roi=roi,
        )
        min_fraction = float(content_coverage["min_fraction_inside_roi"])
        window_size = window_end - window_start + 1

        if min_fraction >= coverage_threshold or window_size < 2 * min_window_size:
            refined_windows.append((window_start, window_end))
            refinement_records.append(
                {
                    "window": {"start": window_start, "end": window_end, "size": window_size},
                    "action": "keep",
                    "reason": "coverage_ok" if min_fraction >= coverage_threshold else "too_small_to_split",
                    "min_fraction_inside_roi": min_fraction,
                    "mean_fraction_inside_roi": float(content_coverage["mean_fraction_inside_roi"]),
                    "roi": roi,
                }
            )
            continue

        split_edge = find_content_coverage_split_edge(
            content_coverage=content_coverage,
            window_start=window_start,
            window_end=window_end,
            edge_scores=edge_scores,
            min_window_size=min_split_window_size,
            coverage_threshold=coverage_threshold,
        )

        if split_edge is None:
            refined_windows.append((window_start, window_end))
            refinement_records.append(
                {
                    "window": {"start": window_start, "end": window_end, "size": window_size},
                    "action": "keep",
                    "reason": "no_valid_split_edge",
                    "min_fraction_inside_roi": min_fraction,
                    "mean_fraction_inside_roi": float(content_coverage["mean_fraction_inside_roi"]),
                    "roi": roi,
                }
            )
            continue

        left_window = (window_start, split_edge)
        right_window = (split_edge + 1, window_end)
        refinement_records.append(
            {
                "window": {"start": window_start, "end": window_end, "size": window_size},
                "action": "split",
                "reason": "roi_content_coverage_below_threshold",
                "coverage_threshold": coverage_threshold,
                "min_fraction_inside_roi": min_fraction,
                "mean_fraction_inside_roi": float(content_coverage["mean_fraction_inside_roi"]),
                "split_edge": split_edge,
                "split_edge_score": float(edge_scores.get(split_edge, 0.0)),
                "left_window": {"start": left_window[0], "end": left_window[1], "size": left_window[1] - left_window[0] + 1},
                "right_window": {"start": right_window[0], "end": right_window[1], "size": right_window[1] - right_window[0] + 1},
                "roi": roi,
            }
        )
        pending_windows.insert(0, right_window)
        pending_windows.insert(0, left_window)

    return sorted(refined_windows, key=lambda item: item[0]), refinement_records


def prepare_window_roi_input_dir(
    *,
    coarse_dir: str,
    window_start: int,
    window_end: int,
    window_input_dir: str,
    roi: Dict[str, int],
) -> None:
    ensure_clean_dir(window_input_dir)
    for offset, global_idx in enumerate(range(window_start, window_end + 1), start=1):
        src_path = os.path.join(coarse_dir, f"registered_{global_idx:03d}.png")
        if not os.path.exists(src_path):
            raise RuntimeError(f"Missing expanded coarse-registered frame: {src_path}")
        image = np.array(Image.open(src_path).convert("L")).astype(np.float32)
        if image.max() > 1.0:
            image /= 255.0
        roi_image = crop_roi(image, roi)
        if roi_image.shape != (int(roi["size"]), int(roi["size"])):
            raise RuntimeError(f"ROI crop has invalid shape {roi_image.shape} for frame {global_idx}")
        dst_path = os.path.join(window_input_dir, f"registered_{offset:03d}.png")
        save_image_uint8(roi_image, dst_path)


def copy_window_roi_results_to_final(
    *,
    window_registered_dir: str,
    final_registered_dir: str,
    final_expanded_dir: str,
    global_start_idx: int,
    roi: Dict[str, int],
    canvas_info: Dict[str, object],
) -> List[Dict[str, str]]:
    copied_files: List[Dict[str, str]] = []
    registered_filenames = sorted(
        [name for name in os.listdir(window_registered_dir) if name.lower().startswith("registered_")]
    )
    for offset, filename in enumerate(registered_filenames):
        if not filename.lower().startswith("registered_"):
            continue
        global_idx = global_start_idx + offset
        src_path = os.path.join(window_registered_dir, filename)
        roi_dst_name = f"registered_{global_idx:03d}.png"
        roi_dst_path = os.path.join(final_registered_dir, roi_dst_name)
        if os.path.exists(roi_dst_path):
            raise RuntimeError(f"Duplicate final ROI output frame detected: {roi_dst_path}")
        shutil.copy2(src_path, roi_dst_path)

        roi_image = np.array(Image.open(src_path).convert("L")).astype(np.float32)
        if roi_image.max() > 1.0:
            roi_image /= 255.0
        expanded_image = paste_roi_on_canvas(roi_image, roi, canvas_info)
        expanded_dst_path = os.path.join(final_expanded_dir, roi_dst_name)
        if os.path.exists(expanded_dst_path):
            raise RuntimeError(f"Duplicate expanded output frame detected: {expanded_dst_path}")
        save_image_uint8(expanded_image, expanded_dst_path)

        copied_files.append({"roi": roi_dst_path, "expanded": expanded_dst_path})
    return copied_files


def run_windowed_vxm(
    *,
    coarse_dir: str,
    windows: List[Tuple[int, int]],
    model_path: str,
    strategy: str,
    template_index: Union[str, int],
    output_root: str,
    final_registered_dir: str,
) -> List[Dict[str, object]]:
    test_module = load_module("portable_vxm_test_module", os.path.join(SRC_DIR, "test.py"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = test_module.load_model(model_path, device)

    window_records: List[Dict[str, object]] = []
    for window_idx, (window_start, window_end) in enumerate(windows, start=1):
        window_name = f"{window_start}-{window_end}"
        window_output_dir = os.path.join(output_root, window_name)
        ensure_clean_dir(window_output_dir)
        window_input_dir = os.path.join(window_output_dir, "window_input")
        prepare_window_input_dir(
            coarse_dir=coarse_dir,
            window_start=window_start,
            window_end=window_end,
            window_input_dir=window_input_dir,
        )

        print("\n" + "#" * 72)
        print(f"Window {window_idx}/{len(windows)}: {window_name}")
        print("#" * 72)

        test_module.OUTPUT_DIR = window_output_dir
        test_module.SAVE_REGISTERED_IMAGES = True
        test_module.REGISTRATION_STRATEGY = strategy
        test_module.TEMPLATE_INDEX = template_index
        test_module.test_sequence(model, window_input_dir, 1, window_end - window_start + 1, device)

        window_registered_dir = os.path.join(window_output_dir, "sequence_test", "registered_images")
        copied_files = copy_window_results_to_final(
            window_registered_dir=window_registered_dir,
            final_registered_dir=final_registered_dir,
            global_start_idx=window_start,
        )
        window_records.append(
            {
                "window_index": window_idx,
                "window_name": window_name,
                "start": window_start,
                "end": window_end,
                "size": window_end - window_start + 1,
                "output_dir": window_output_dir,
                "input_dir": window_input_dir,
                "registered_dir": window_registered_dir,
                "copied_files": copied_files,
            }
        )

    return window_records


def run_expanded_windowed_vxm(
    *,
    coarse_dir: str,
    windows: List[Tuple[int, int]],
    model_path: str,
    strategy: str,
    template_index: Union[str, int],
    output_root: str,
    final_registered_dir: str,
    final_expanded_dir: str,
    frame_records_by_idx: Dict[int, Dict[str, object]],
    canvas_info: Dict[str, object],
    roi_size: int,
    roi_selection_mode: str,
) -> List[Dict[str, object]]:
    test_module = load_module("portable_vxm_test_module", os.path.join(SRC_DIR, "test.py"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = test_module.load_model(model_path, device)

    window_records: List[Dict[str, object]] = []
    for window_idx, (window_start, window_end) in enumerate(windows, start=1):
        window_name = f"{window_start}-{window_end}"
        window_output_dir = os.path.join(output_root, window_name)
        ensure_clean_dir(window_output_dir)
        window_input_dir = os.path.join(window_output_dir, "window_input")
        if roi_selection_mode == "content_optimal":
            roi = choose_content_optimal_window_roi(
                coarse_dir=coarse_dir,
                window_start=window_start,
                window_end=window_end,
                frame_records_by_idx=frame_records_by_idx,
                canvas_info=canvas_info,
                roi_size=roi_size,
            )
        else:
            roi = choose_window_roi(
                window_start=window_start,
                window_end=window_end,
                frame_records_by_idx=frame_records_by_idx,
                canvas_info=canvas_info,
                roi_size=roi_size,
            )
        roi_coverage = compute_roi_coverage(
            window_start=window_start,
            window_end=window_end,
            frame_records_by_idx=frame_records_by_idx,
            roi=roi,
        )
        content_coverage = compute_roi_content_coverage(
            coarse_dir=coarse_dir,
            window_start=window_start,
            window_end=window_end,
            roi=roi,
        )
        prepare_window_roi_input_dir(
            coarse_dir=coarse_dir,
            window_start=window_start,
            window_end=window_end,
            window_input_dir=window_input_dir,
            roi=roi,
        )

        with open(os.path.join(window_output_dir, "window_roi.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "window": {"start": window_start, "end": window_end, "size": window_end - window_start + 1},
                    "roi": roi,
                    "coverage": roi_coverage,
                    "content_coverage": content_coverage,
                    "roi_selection_mode": roi_selection_mode,
                    "canvas_info": canvas_info,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )

        print("\n" + "#" * 72)
        print(f"Window {window_idx}/{len(windows)}: {window_name}")
        print(
            f"ROI: x={roi['x']}, y={roi['y']}, size={roi['size']}, "
            f"mode={roi['selection_mode']}, center_frame={roi['center_frame']}"
        )
        if not roi_coverage["fully_covers_frame_bboxes"]:
            print(f"ROI warning: {roi_coverage['uncovered_frame_count']} frame bbox(es) exceed the 512 crop")
        print(
            "ROI content coverage: "
            f"min={content_coverage['min_fraction_inside_roi']:.3f}, "
            f"mean={content_coverage['mean_fraction_inside_roi']:.3f}"
        )
        print("#" * 72)

        test_module.OUTPUT_DIR = window_output_dir
        test_module.SAVE_REGISTERED_IMAGES = True
        test_module.REGISTRATION_STRATEGY = strategy
        test_module.TEMPLATE_INDEX = template_index
        test_module.test_sequence(model, window_input_dir, 1, window_end - window_start + 1, device)

        window_registered_dir = os.path.join(window_output_dir, "sequence_test", "registered_images")
        copied_files = copy_window_roi_results_to_final(
            window_registered_dir=window_registered_dir,
            final_registered_dir=final_registered_dir,
            final_expanded_dir=final_expanded_dir,
            global_start_idx=window_start,
            roi=roi,
            canvas_info=canvas_info,
        )
        window_records.append(
            {
                "window_index": window_idx,
                "window_name": window_name,
                "start": window_start,
                "end": window_end,
                "size": window_end - window_start + 1,
                "output_dir": window_output_dir,
                "input_dir": window_input_dir,
                "registered_dir": window_registered_dir,
                "roi": roi,
                "roi_coverage": roi_coverage,
                "content_coverage": content_coverage,
                "copied_files": copied_files,
            }
        )

    return window_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Global coarse registration + dynamic window partition + windowed VoxelMorph registration."
    )
    parser.add_argument("--image-dir", required=True, help="Input sequence folder.")
    parser.add_argument("--output-root", default=None, help="Pipeline output root.")
    parser.add_argument("--start-idx", type=int, default=1)
    parser.add_argument("--end-idx", type=int, default=None)
    parser.add_argument("--anchor-mode", default="middle_left", choices=["middle_left", "middle_right"])
    parser.add_argument("--preprocess-method", default="sift", choices=["phase_correlation", "sift"])
    parser.add_argument("--model-path", default=os.path.join("models", "best_model.pt"))
    parser.add_argument("--strategy", default="bidirectional", choices=["sequential", "template", "bidirectional"])
    parser.add_argument("--template-index", default="middle")
    parser.add_argument(
        "--partition-mode",
        default="center_out",
        choices=["center_out", "forward"],
        help="Dynamic partition direction. center_out starts from the sequence middle and splits outward.",
    )
    parser.add_argument("--target-window-size", type=int, default=25)
    parser.add_argument("--min-window-size", type=int, default=10)
    parser.add_argument("--max-window-size", type=int, default=40)
    parser.add_argument("--translation-weight", type=float, default=1.0)
    parser.add_argument("--rotation-weight", type=float, default=1.5)
    parser.add_argument("--scale-weight", type=float, default=64.0)
    parser.add_argument("--fallback-penalty", type=float, default=6.0)
    parser.add_argument("--distance-penalty", type=float, default=1.25)
    parser.add_argument("--hard-cut-percentile", type=float, default=85.0)
    parser.add_argument("--hard-cut-bonus", type=float, default=4.0)
    parser.add_argument(
        "--coarse-canvas-mode",
        default="expanded",
        choices=["expanded", "legacy_512"],
        help="Use expanded global coarse canvas before ROI-based VXM, or keep the old 512x512 coarse images.",
    )
    parser.add_argument(
        "--canvas-extra-padding",
        type=int,
        default=32,
        help="Extra border added around the transform-derived expanded canvas.",
    )
    parser.add_argument(
        "--roi-size",
        type=int,
        default=512,
        help="Square crop size passed to VoxelMorph for each dynamic window.",
    )
    parser.add_argument(
        "--roi-selection-mode",
        default="content_optimal",
        choices=["content_optimal", "center_frame"],
        help="How to choose the 512x512 crop inside the expanded coarse canvas.",
    )
    parser.add_argument(
        "--zero-coarse-edges",
        nargs="*",
        default=None,
        help="Frame-edge left indices to replace with identity during global coarse accumulation, e.g. 197 or 197,250.",
    )
    parser.add_argument(
        "--force-window-boundaries",
        nargs="*",
        default=None,
        help="Frame-edge left indices that must be used as dynamic window boundaries, e.g. 60 means 60|61.",
    )
    parser.add_argument(
        "--roi-coverage-split-threshold",
        type=float,
        default=0.4,
        help="After dynamic partitioning, recursively split expanded-canvas windows whose minimum per-frame ROI content coverage is below this threshold. Set <=0 to disable.",
    )
    parser.add_argument(
        "--roi-coverage-min-split-window-size",
        type=int,
        default=5,
        help="Minimum subwindow size allowed during ROI-coverage-driven refinement.",
    )
    parsed_args = parser.parse_args()
    zero_coarse_edges = parse_int_list(parsed_args.zero_coarse_edges)
    force_window_boundaries = parse_int_list(parsed_args.force_window_boundaries)

    image_dir = parsed_args.image_dir if os.path.isabs(parsed_args.image_dir) else os.path.join(SCRIPT_DIR, parsed_args.image_dir)
    model_path = parsed_args.model_path if os.path.isabs(parsed_args.model_path) else os.path.join(SCRIPT_DIR, parsed_args.model_path)
    template_index = parse_template_index(str(parsed_args.template_index))

    image_paths = partition.list_images(image_dir)
    if not image_paths:
        raise RuntimeError(f"No images found in: {image_dir}")

    end_idx = parsed_args.end_idx if parsed_args.end_idx is not None else len(image_paths)
    if parsed_args.start_idx < 1 or end_idx > len(image_paths) or parsed_args.start_idx >= end_idx:
        raise ValueError(f"Invalid range {parsed_args.start_idx}..{end_idx}, available 1..{len(image_paths)}")

    selected_paths = image_paths[parsed_args.start_idx - 1 : end_idx]
    sequence_name = os.path.basename(os.path.normpath(image_dir))

    if parsed_args.output_root is None:
        output_root = os.path.join(SCRIPT_DIR, "outputs", f"{sequence_name}_dynamic_windowed_vxm")
    else:
        output_root = parsed_args.output_root if os.path.isabs(parsed_args.output_root) else os.path.join(SCRIPT_DIR, parsed_args.output_root)

    os.makedirs(output_root, exist_ok=True)
    coarse_dir = os.path.join(output_root, "global_coarse", "registered_images")
    partition_dir = os.path.join(output_root, "dynamic_partition")
    window_runs_dir = os.path.join(output_root, "window_runs")
    final_registered_dir = os.path.join(output_root, "final_sequence", "registered_images")
    final_expanded_dir = os.path.join(output_root, "final_sequence_expanded", "registered_images")
    os.makedirs(partition_dir, exist_ok=True)
    os.makedirs(window_runs_dir, exist_ok=True)
    ensure_clean_dir(final_registered_dir)
    if parsed_args.coarse_canvas_mode == "expanded":
        ensure_clean_dir(final_expanded_dir)

    print("=" * 72)
    print("Dynamic windowed VoxelMorph pipeline")
    print("=" * 72)
    print(f"Image dir: {image_dir}")
    print(f"Range: {parsed_args.start_idx}..{end_idx}")
    print(f"Model path: {model_path}")
    print(f"Preprocess method: {parsed_args.preprocess_method}")
    print(f"Anchor mode: {parsed_args.anchor_mode}")
    print(f"Coarse canvas mode: {parsed_args.coarse_canvas_mode}")
    if zero_coarse_edges:
        print(f"Zeroed coarse edges: {', '.join(str(edge) + '->' + str(edge + 1) for edge in zero_coarse_edges)}")
    if force_window_boundaries:
        print(f"Forced window boundaries: {', '.join(str(edge) + '|' + str(edge + 1) for edge in force_window_boundaries)}")
    print(
        "Window params: "
        f"target={parsed_args.target_window_size}, min={parsed_args.min_window_size}, max={parsed_args.max_window_size}"
    )
    print(f"Output root: {output_root}")

    coarse_result = compute_global_coarse_registration(
        image_paths=selected_paths,
        start_idx=parsed_args.start_idx,
        preprocess_method=parsed_args.preprocess_method,
        anchor_mode=parsed_args.anchor_mode,
        translation_weight=parsed_args.translation_weight,
        rotation_weight=parsed_args.rotation_weight,
        scale_weight=parsed_args.scale_weight,
        fallback_penalty=parsed_args.fallback_penalty,
        zero_coarse_edges=zero_coarse_edges,
    )

    center_idx = int(coarse_result["anchor_frame"])
    if parsed_args.partition_mode == "center_out":
        windows, hard_cut_threshold = build_center_out_dynamic_windows_from_scores(
            start_idx=parsed_args.start_idx,
            end_idx=end_idx,
            center_idx=center_idx,
            edge_scores=coarse_result["edge_scores"],
            target_window_size=parsed_args.target_window_size,
            min_window_size=parsed_args.min_window_size,
            max_window_size=parsed_args.max_window_size,
            distance_penalty=parsed_args.distance_penalty,
            hard_cut_percentile=parsed_args.hard_cut_percentile,
            hard_cut_bonus=parsed_args.hard_cut_bonus,
        )
    else:
        windows, hard_cut_threshold = build_dynamic_windows_from_scores(
            start_idx=parsed_args.start_idx,
            end_idx=end_idx,
            edge_scores=coarse_result["edge_scores"],
            target_window_size=parsed_args.target_window_size,
            min_window_size=parsed_args.min_window_size,
            max_window_size=parsed_args.max_window_size,
            distance_penalty=parsed_args.distance_penalty,
            hard_cut_percentile=parsed_args.hard_cut_percentile,
            hard_cut_bonus=parsed_args.hard_cut_bonus,
        )

    windows = apply_forced_window_boundaries(
        windows=windows,
        forced_boundaries=force_window_boundaries,
        start_idx=parsed_args.start_idx,
        end_idx=end_idx,
    )

    canvas_info = None
    if parsed_args.coarse_canvas_mode == "expanded":
        if parsed_args.canvas_extra_padding < 0:
            raise ValueError("--canvas-extra-padding must be >= 0")
        if parsed_args.roi_size != partition.MODEL_INPUT_SIZE:
            raise ValueError("The current VoxelMorph checkpoint expects --roi-size 512")
        canvas_info = compute_expanded_canvas_info(
            border_totals=coarse_result["border_totals"],
            base_size=partition.MODEL_INPUT_SIZE,
            extra_padding=parsed_args.canvas_extra_padding,
        )
        for frame_record in coarse_result["frame_records"]:
            global_idx = int(frame_record["frame"])
            geometry = compute_canvas_geometry(
                coarse_result["cumulative_transforms"][global_idx],
                canvas_info,
                partition.MODEL_INPUT_SIZE,
            )
            frame_record.update(geometry)

    save_global_coarse_images(
        coarse_dir=coarse_dir,
        frame_records=coarse_result["frame_records"],
        cumulative_transforms=coarse_result["cumulative_transforms"],
        canvas_info=canvas_info,
    )

    roi_coverage_refinement_records: List[Dict[str, object]] = []
    initial_windows = list(windows)
    frame_records_by_idx = {int(record["frame"]): record for record in coarse_result["frame_records"]}
    if canvas_info is not None and parsed_args.roi_coverage_split_threshold > 0:
        windows, roi_coverage_refinement_records = refine_windows_by_roi_content_coverage(
            windows=windows,
            coarse_dir=coarse_dir,
            frame_records_by_idx=frame_records_by_idx,
            canvas_info=canvas_info,
            roi_size=parsed_args.roi_size,
            roi_selection_mode=parsed_args.roi_selection_mode,
            edge_scores=coarse_result["edge_scores"],
            min_split_window_size=parsed_args.roi_coverage_min_split_window_size,
            coverage_threshold=parsed_args.roi_coverage_split_threshold,
        )

    partition_summary = {
        "config": {
            "image_dir": image_dir,
            "start_idx": parsed_args.start_idx,
            "end_idx": end_idx,
            "model_path": model_path,
            "anchor_mode": parsed_args.anchor_mode,
            "anchor_frame": coarse_result["anchor_frame"],
            "preprocess_method": parsed_args.preprocess_method,
            "strategy": parsed_args.strategy,
            "template_index": template_index,
            "partition_mode": parsed_args.partition_mode,
            "partition_center_frame": center_idx,
            "target_window_size": parsed_args.target_window_size,
            "min_window_size": parsed_args.min_window_size,
            "max_window_size": parsed_args.max_window_size,
            "translation_weight": parsed_args.translation_weight,
            "rotation_weight": parsed_args.rotation_weight,
            "scale_weight": parsed_args.scale_weight,
            "fallback_penalty": parsed_args.fallback_penalty,
            "distance_penalty": parsed_args.distance_penalty,
            "hard_cut_percentile": parsed_args.hard_cut_percentile,
            "hard_cut_threshold": hard_cut_threshold,
            "hard_cut_bonus": parsed_args.hard_cut_bonus,
            "coarse_canvas_mode": parsed_args.coarse_canvas_mode,
            "canvas_extra_padding": parsed_args.canvas_extra_padding,
            "roi_size": parsed_args.roi_size,
            "roi_selection_mode": parsed_args.roi_selection_mode,
            "zero_coarse_edges": zero_coarse_edges,
            "force_window_boundaries": force_window_boundaries,
            "roi_coverage_split_threshold": parsed_args.roi_coverage_split_threshold,
            "roi_coverage_min_split_window_size": parsed_args.roi_coverage_min_split_window_size,
        },
        "canvas_info": canvas_info,
        "max_border_requirements": coarse_result["border_totals"],
        "edge_records": coarse_result["edge_records"],
        "frame_records": coarse_result["frame_records"],
        "initial_dynamic_windows": [
            {"start": start, "end": end, "size": end - start + 1} for start, end in initial_windows
        ],
        "roi_coverage_refinement_records": roi_coverage_refinement_records,
        "dynamic_windows": [{"start": start, "end": end, "size": end - start + 1} for start, end in windows],
    }
    summary_path = os.path.join(partition_dir, "dynamic_partition_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(partition_summary, handle, ensure_ascii=False, indent=2)
    partition.plot_edge_scores(
        output_path=os.path.join(partition_dir, "edge_scores.png"),
        edge_scores=coarse_result["edge_scores"],
        windows=windows,
        hard_cut_threshold=hard_cut_threshold,
    )

    print("\nSuggested dynamic windows:")
    for start, end in windows:
        print(f"  {start}-{end} (size={end - start + 1})")

    print("\nSaving globally coarse-aligned images to:")
    print(f"  {coarse_dir}")
    if canvas_info is not None:
        print("Expanded canvas:")
        print(
            f"  {canvas_info['width']}x{canvas_info['height']} "
            f"(left={canvas_info['left']}, right={canvas_info['right']}, "
            f"top={canvas_info['top']}, bottom={canvas_info['bottom']})"
        )
        window_records = run_expanded_windowed_vxm(
            coarse_dir=coarse_dir,
            windows=windows,
            model_path=model_path,
            strategy=parsed_args.strategy,
            template_index=template_index,
            output_root=window_runs_dir,
            final_registered_dir=final_registered_dir,
            final_expanded_dir=final_expanded_dir,
            frame_records_by_idx=frame_records_by_idx,
            canvas_info=canvas_info,
            roi_size=parsed_args.roi_size,
            roi_selection_mode=parsed_args.roi_selection_mode,
        )
    else:
        window_records = run_windowed_vxm(
            coarse_dir=coarse_dir,
            windows=windows,
            model_path=model_path,
            strategy=parsed_args.strategy,
            template_index=template_index,
            output_root=window_runs_dir,
            final_registered_dir=final_registered_dir,
        )

    final_summary = {
        "pipeline": "dynamic_windowed_vxm",
        "coarse_anchor_frame": coarse_result["anchor_frame"],
        "coarse_canvas_mode": parsed_args.coarse_canvas_mode,
        "canvas_info": canvas_info,
        "roi_selection_mode": parsed_args.roi_selection_mode,
        "zero_coarse_edges": zero_coarse_edges,
        "force_window_boundaries": force_window_boundaries,
        "output_root": output_root,
        "global_coarse_dir": coarse_dir,
        "final_registered_dir": final_registered_dir,
        "final_expanded_dir": final_expanded_dir if canvas_info is not None else None,
        "window_records": window_records,
    }
    final_summary_path = os.path.join(output_root, "pipeline_summary.json")
    with open(final_summary_path, "w", encoding="utf-8") as handle:
        json.dump(final_summary, handle, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print("Pipeline completed")
    print("=" * 72)
    print(f"Dynamic partition summary: {summary_path}")
    print(f"Pipeline summary: {final_summary_path}")
    print(f"Final registered sequence: {final_registered_dir}")
    if canvas_info is not None:
        print(f"Final expanded sequence: {final_expanded_dir}")


if __name__ == "__main__":
    main()
