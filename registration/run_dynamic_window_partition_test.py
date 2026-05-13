"""
Dynamic window partition test driven by coarse registration jumps.

Workflow:
1. load a sequence range as 512x512 grayscale images
2. compute coarse registration transforms for every adjacent pair
3. pick a center frame as the global anchor and accumulate transforms outward
4. estimate each frame's cumulative displacement and border expansion relative to the anchor
5. partition the sequence into dynamic windows based on jump scores while staying near a target size
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from typing import Dict, List, Tuple

os.environ["VXM_BACKEND"] = "pytorch"
os.environ["NEURITE_BACKEND"] = "pytorch"

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(SCRIPT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from models import apply_preprocessing


IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")
MODEL_INPUT_SIZE = 512


def list_images(image_dir: str) -> List[str]:
    image_paths: List[str] = []
    for ext in IMAGE_EXTENSIONS:
        image_paths.extend(glob.glob(os.path.join(image_dir, ext)))
        image_paths.extend(glob.glob(os.path.join(image_dir, ext.upper())))

    image_paths = sorted(set(image_paths))

    def sort_key(file_path: str):
        filename = os.path.basename(file_path)
        numbers = [int(value) for value in re.findall(r"\d+", filename)]
        if len(numbers) >= 7:
            return (0, *numbers[:7], filename)
        if numbers:
            return (1, *numbers, filename)
        return (2, filename)

    return sorted(image_paths, key=sort_key)


def read_image_512(image_path: str) -> np.ndarray:
    image = np.array(Image.open(image_path).convert("L")).astype(np.float32)
    if image.max() > 1.0:
        image /= 255.0
    if image.shape != (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE):
        image = np.array(Image.fromarray(np.clip(image * 255.0, 0, 255).astype(np.uint8)).resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)))
        image = image.astype(np.float32) / 255.0
    return image.astype(np.float32)


def to_homogeneous(transform_2x3: np.ndarray) -> np.ndarray:
    matrix = np.eye(3, dtype=np.float32)
    matrix[:2, :] = transform_2x3.astype(np.float32)
    return matrix


def extract_transform_matrix(preproc_info: Dict[str, object]) -> np.ndarray:
    transform_matrix = preproc_info.get("transform_matrix")
    if transform_matrix is not None:
        return np.asarray(transform_matrix, dtype=np.float32)

    shift_x = float(preproc_info.get("shift_x", 0.0))
    shift_y = float(preproc_info.get("shift_y", 0.0))
    return np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)


def compute_edge_score(
    preproc_info: Dict[str, object],
    translation_weight: float,
    rotation_weight: float,
    scale_weight: float,
    fallback_penalty: float,
) -> float:
    transform_matrix = extract_transform_matrix(preproc_info)
    tx = float(transform_matrix[0, 2])
    ty = float(transform_matrix[1, 2])
    translation_mag = math.sqrt(tx * tx + ty * ty)

    if "scale" in preproc_info and "rotation_deg" in preproc_info:
        scale = float(preproc_info["scale"])
        rotation_deg = abs(float(preproc_info["rotation_deg"]))
    else:
        a, b, _ = transform_matrix[0]
        c, d, _ = transform_matrix[1]
        scale_x = float(math.sqrt(a * a + c * c))
        scale_y = float(math.sqrt(b * b + d * d))
        scale = (scale_x + scale_y) / 2.0
        rotation_deg = abs(float(np.degrees(np.arctan2(c, a))))

    score = translation_weight * translation_mag
    score += scale_weight * abs(scale - 1.0)
    score += rotation_weight * rotation_deg
    method = str(preproc_info.get("method", ""))
    if "phase_correlation" in method:
        score += fallback_penalty
    return float(score)


def transform_corners(transform_3x3: np.ndarray, width: int, height: int) -> np.ndarray:
    corners = np.array(
        [
            [0.0, 0.0, 1.0],
            [float(width), 0.0, 1.0],
            [float(width), float(height), 1.0],
            [0.0, float(height), 1.0],
        ],
        dtype=np.float32,
    )
    transformed = (transform_3x3 @ corners.T).T
    return transformed[:, :2]


def compute_border_requirements(transform_3x3: np.ndarray, width: int, height: int) -> Dict[str, float]:
    corners = transform_corners(transform_3x3, width, height)
    min_x = float(np.min(corners[:, 0]))
    max_x = float(np.max(corners[:, 0]))
    min_y = float(np.min(corners[:, 1]))
    max_y = float(np.max(corners[:, 1]))
    return {
        "left": max(0.0, -min_x),
        "right": max(0.0, max_x - width),
        "top": max(0.0, -min_y),
        "bottom": max(0.0, max_y - height),
        "bbox_min_x": min_x,
        "bbox_max_x": max_x,
        "bbox_min_y": min_y,
        "bbox_max_y": max_y,
    }


def choose_anchor_index(num_frames: int, anchor_mode: str) -> int:
    if anchor_mode == "middle_left":
        return (num_frames - 1) // 2
    if anchor_mode == "middle_right":
        return num_frames // 2
    raise ValueError(f"Unsupported anchor_mode: {anchor_mode}")


def build_dynamic_windows(
    start_idx: int,
    end_idx: int,
    edge_scores: Dict[int, float],
    target_size: int,
    min_size: int,
    max_size: int,
    distance_penalty: float,
    hard_cut_threshold: float,
    hard_cut_bonus: float,
) -> List[Tuple[int, int]]:
    if min_size < 2:
        raise ValueError("min-size must be at least 2")
    if not (min_size <= target_size <= max_size):
        raise ValueError("Require min-size <= target-size <= max-size")

    windows: List[Tuple[int, int]] = []
    current_start = start_idx

    while current_start <= end_idx:
        remaining = end_idx - current_start + 1
        if remaining <= max_size:
            if remaining < min_size and windows:
                prev_start, _prev_end = windows[-1]
                windows[-1] = (prev_start, end_idx)
            else:
                windows.append((current_start, end_idx))
            break

        candidate_end_min = current_start + min_size - 1
        candidate_end_max = min(current_start + max_size - 1, end_idx - 1)
        best_end = candidate_end_min
        best_score = -float("inf")

        for candidate_end in range(candidate_end_min, candidate_end_max + 1):
            size = candidate_end - current_start + 1
            edge_score = edge_scores.get(candidate_end, 0.0)
            score = edge_score - distance_penalty * abs(size - target_size)
            if edge_score >= hard_cut_threshold:
                score += hard_cut_bonus
            if score > best_score:
                best_score = score
                best_end = candidate_end

        windows.append((current_start, best_end))
        current_start = best_end + 1

    return windows


def plot_edge_scores(
    output_path: str,
    edge_scores: Dict[int, float],
    windows: List[Tuple[int, int]],
    hard_cut_threshold: float,
) -> None:
    if not edge_scores:
        return

    xs = sorted(edge_scores.keys())
    ys = [edge_scores[x] for x in xs]

    plt.figure(figsize=(16, 5))
    plt.plot(xs, ys, marker="o", linewidth=1.5, markersize=4)
    plt.axhline(hard_cut_threshold, color="tab:red", linestyle="--", linewidth=1.2, label="hard-cut threshold")
    for start_idx, end_idx in windows[:-1]:
        plt.axvline(end_idx, color="tab:green", linestyle=":", linewidth=1.0)
    plt.xlabel("Edge index k (cut between k and k+1)")
    plt.ylabel("Jump score")
    plt.title("Dynamic window partition scores")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def to_json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: to_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [to_json_safe(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamic window partition test driven by coarse registration jumps.")
    parser.add_argument("--image-dir", required=True, help="Input sequence folder.")
    parser.add_argument("--output-dir", default=os.path.join(SCRIPT_DIR, "outputs", "dynamic_window_partition_test"))
    parser.add_argument("--start-idx", type=int, default=1)
    parser.add_argument("--end-idx", type=int, default=200)
    parser.add_argument("--anchor-mode", default="middle_left", choices=["middle_left", "middle_right"])
    parser.add_argument("--preprocess-method", default="sift", choices=["phase_correlation", "sift"])
    parser.add_argument("--target-window-size", type=int, default=21)
    parser.add_argument("--min-window-size", type=int, default=15)
    parser.add_argument("--max-window-size", type=int, default=27)
    parser.add_argument("--translation-weight", type=float, default=1.0)
    parser.add_argument("--rotation-weight", type=float, default=1.5)
    parser.add_argument("--scale-weight", type=float, default=64.0)
    parser.add_argument("--fallback-penalty", type=float, default=6.0)
    parser.add_argument("--distance-penalty", type=float, default=1.25)
    parser.add_argument("--hard-cut-percentile", type=float, default=85.0)
    parser.add_argument("--hard-cut-bonus", type=float, default=4.0)
    args = parser.parse_args()

    image_dir = args.image_dir if os.path.isabs(args.image_dir) else os.path.join(SCRIPT_DIR, args.image_dir)
    output_dir = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(SCRIPT_DIR, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    image_paths = list_images(image_dir)
    if args.start_idx < 1 or args.end_idx > len(image_paths) or args.start_idx >= args.end_idx:
        raise ValueError(f"Invalid range {args.start_idx}..{args.end_idx}, available 1..{len(image_paths)}")

    selected_paths = image_paths[args.start_idx - 1 : args.end_idx]
    num_frames = len(selected_paths)
    anchor_local_idx = choose_anchor_index(num_frames, args.anchor_mode)
    anchor_global_idx = args.start_idx + anchor_local_idx

    print("=" * 72)
    print("Dynamic window partition test")
    print("=" * 72)
    print(f"Image dir: {image_dir}")
    print(f"Range: {args.start_idx}..{args.end_idx}")
    print(f"Frames: {num_frames}")
    print(f"Anchor mode: {args.anchor_mode}")
    print(f"Anchor frame: {anchor_global_idx}")
    print(f"Preprocess method: {args.preprocess_method}")
    print(
        "Window params: "
        f"target={args.target_window_size}, min={args.min_window_size}, max={args.max_window_size}, "
        f"distance_penalty={args.distance_penalty}"
    )
    print(
        "Score params: "
        f"translation={args.translation_weight}, rotation={args.rotation_weight}, "
        f"scale={args.scale_weight}, fallback_penalty={args.fallback_penalty}"
    )

    images = [read_image_512(path) for path in selected_paths]
    edge_records: List[Dict[str, object]] = []
    edge_scores: Dict[int, float] = {}
    forward_transforms: Dict[int, np.ndarray] = {}

    for local_idx in range(num_frames - 1):
        global_left_idx = args.start_idx + local_idx
        global_right_idx = global_left_idx + 1
        moving = images[local_idx]
        fixed = images[local_idx + 1]
        mask = ((moving > 0.01) | (fixed > 0.01)).astype(np.float32)

        try:
            _aligned, preproc_info = apply_preprocessing(
                moving,
                fixed,
                method=args.preprocess_method,
                fallback_to_phase_correlation=True,
                mask=mask,
            )
        except RuntimeError as exc:
            print(f"  Warning: forced phase-correlation fallback on edge {global_left_idx}->{global_right_idx}: {exc}")
            _aligned, preproc_info = apply_preprocessing(
                moving,
                fixed,
                method="phase_correlation",
                fallback_to_phase_correlation=False,
                mask=mask,
            )
            preproc_info["method"] = "phase_correlation (forced fallback after sift error)"
            preproc_info["sift_error"] = str(exc)

        transform_3x3 = to_homogeneous(extract_transform_matrix(preproc_info))
        forward_transforms[global_left_idx] = transform_3x3

        score = compute_edge_score(
            preproc_info,
            translation_weight=args.translation_weight,
            rotation_weight=args.rotation_weight,
            scale_weight=args.scale_weight,
            fallback_penalty=args.fallback_penalty,
        )
        edge_scores[global_left_idx] = score

        edge_records.append(
            {
                "edge": f"{global_left_idx}->{global_right_idx}",
                "left_frame": global_left_idx,
                "right_frame": global_right_idx,
                "method": preproc_info.get("method", args.preprocess_method),
                "score": score,
                "transform_matrix": transform_3x3.tolist(),
                "preproc_info": to_json_safe(preproc_info),
            }
        )

    cumulative_transforms: Dict[int, np.ndarray] = {anchor_global_idx: np.eye(3, dtype=np.float32)}

    for global_idx in range(anchor_global_idx - 1, args.start_idx - 1, -1):
        cumulative_transforms[global_idx] = cumulative_transforms[global_idx + 1] @ forward_transforms[global_idx]

    for global_idx in range(anchor_global_idx + 1, args.end_idx + 1):
        inverse_transform = np.linalg.inv(forward_transforms[global_idx - 1])
        cumulative_transforms[global_idx] = cumulative_transforms[global_idx - 1] @ inverse_transform

    frame_records: List[Dict[str, object]] = []
    border_totals = {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0}
    for global_idx in range(args.start_idx, args.end_idx + 1):
        transform = cumulative_transforms[global_idx]
        border_info = compute_border_requirements(transform, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
        tx = float(transform[0, 2])
        ty = float(transform[1, 2])
        displacement = math.sqrt(tx * tx + ty * ty)
        for key in border_totals:
            border_totals[key] = max(border_totals[key], border_info[key])
        frame_records.append(
            {
                "frame": global_idx,
                "cumulative_transform": transform.tolist(),
                "translation_x": tx,
                "translation_y": ty,
                "translation_magnitude": displacement,
                "border_requirements": border_info,
            }
        )

    score_values = np.array(list(edge_scores.values()), dtype=np.float32)
    hard_cut_threshold = float(np.percentile(score_values, args.hard_cut_percentile)) if len(score_values) else 0.0

    windows = build_dynamic_windows(
        start_idx=args.start_idx,
        end_idx=args.end_idx,
        edge_scores=edge_scores,
        target_size=args.target_window_size,
        min_size=args.min_window_size,
        max_size=args.max_window_size,
        distance_penalty=args.distance_penalty,
        hard_cut_threshold=hard_cut_threshold,
        hard_cut_bonus=args.hard_cut_bonus,
    )

    output = {
        "config": {
            "image_dir": image_dir,
            "start_idx": args.start_idx,
            "end_idx": args.end_idx,
            "anchor_mode": args.anchor_mode,
            "anchor_frame": anchor_global_idx,
            "preprocess_method": args.preprocess_method,
            "target_window_size": args.target_window_size,
            "min_window_size": args.min_window_size,
            "max_window_size": args.max_window_size,
            "translation_weight": args.translation_weight,
            "rotation_weight": args.rotation_weight,
            "scale_weight": args.scale_weight,
            "fallback_penalty": args.fallback_penalty,
            "distance_penalty": args.distance_penalty,
            "hard_cut_percentile": args.hard_cut_percentile,
            "hard_cut_threshold": hard_cut_threshold,
            "hard_cut_bonus": args.hard_cut_bonus,
        },
        "max_border_requirements": border_totals,
        "edge_records": edge_records,
        "frame_records": frame_records,
        "dynamic_windows": [{"start": start_idx, "end": end_idx, "size": end_idx - start_idx + 1} for start_idx, end_idx in windows],
    }

    summary_path = os.path.join(output_dir, "dynamic_partition_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    plot_edge_scores(
        output_path=os.path.join(output_dir, "edge_scores.png"),
        edge_scores=edge_scores,
        windows=windows,
        hard_cut_threshold=hard_cut_threshold,
    )

    print("\nSuggested dynamic windows:")
    for start_idx, end_idx in windows:
        print(f"  {start_idx}-{end_idx} (size={end_idx - start_idx + 1})")

    print("\nMax border requirements relative to anchor:")
    print(
        f"  left={border_totals['left']:.1f}, right={border_totals['right']:.1f}, "
        f"top={border_totals['top']:.1f}, bottom={border_totals['bottom']:.1f}"
    )
    print(f"\nSaved summary: {summary_path}")
    print(f"Saved plot: {os.path.join(output_dir, 'edge_scores.png')}")


if __name__ == "__main__":
    main()
