"""
Module: pre_process.py
Description:
    1. 兼容中文路径读取。
    2. 支持多种格式混合 (.bmp, .tif, .tiff)。
    3. 实现自然排序。
    4. 打包为 .npz。
    5. 离线预计算 phase correlation shift。
"""

import argparse
import os
import re
from pathlib import Path

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

RAW_DATA_CANDIDATES = [
    PROJECT_ROOT / "data" / "优质序列-用于配准训练",
    PROJECT_ROOT / "data" / "raw",
]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
IMG_SIZE = 512
VALID_EXTENSIONS = {'.tiff', '.tif', '.bmp', '.png', '.jpg', '.jpeg'}


def resolve_default_input_dir():
    for path in RAW_DATA_CANDIDATES:
        if path.exists():
            return path
    return RAW_DATA_CANDIDATES[-1]


def read_image_with_chinese_path(file_path):
    """兼容中文路径读取。"""
    try:
        img_array = np.fromfile(file_path, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
        return img
    except Exception as e:
        print(f"读取失败: {file_path}, Error: {e}")
        return None


def natural_sort_key(s):
    """实现自然排序，兼容普通编号和中文时间戳。"""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', str(s))]


def compute_phase_correlation_shift(moving, fixed):
    """使用相位相关算法计算两幅图像之间的平移量。"""
    if moving.shape != fixed.shape:
        raise ValueError(f"图像尺寸不匹配: moving {moving.shape} vs fixed {fixed.shape}")

    f_fixed = np.fft.fft2(fixed)
    f_moving = np.fft.fft2(moving)
    cross_spectrum = f_fixed * f_moving.conj()
    cross_power = cross_spectrum / (np.abs(cross_spectrum) + 1e-10)
    correlation = np.abs(np.fft.ifft2(cross_power))

    peak_y, peak_x = np.unravel_index(np.argmax(correlation), correlation.shape)
    shift_y = peak_y if peak_y <= fixed.shape[0] // 2 else peak_y - fixed.shape[0]
    shift_x = peak_x if peak_x <= fixed.shape[1] // 2 else peak_x - fixed.shape[1]
    return float(shift_x), float(shift_y)


def collect_image_files(sequence_dir):
    """收集并排序序列内所有支持的图像文件。"""
    image_files = []
    for root, _, files in os.walk(sequence_dir):
        for file_name in files:
            if Path(file_name).suffix.lower() in VALID_EXTENSIONS:
                image_files.append(os.path.join(root, file_name))

    image_files.sort(key=natural_sort_key)
    return image_files


def load_volume(image_files, img_size):
    """读取单个序列并堆叠成 (Frames, H, W)。"""
    frames = []
    kept_files = []

    for file_path in image_files:
        img = read_image_with_chinese_path(file_path)
        if img is None:
            continue

        if img.shape != (img_size, img_size):
            img = cv2.resize(img, (img_size, img_size))

        img = img.astype(np.float32) / 255.0
        frames.append(img)
        kept_files.append(Path(file_path).name)

    if not frames:
        return None, []

    return np.ascontiguousarray(np.stack(frames, axis=0)), kept_files


def compute_offline_phase_shifts(volume_np, frame_gap):
    """为相邻 frame pair 离线计算 phase correlation shift。"""
    num_pairs = volume_np.shape[0] - frame_gap
    phase_shifts = np.zeros((num_pairs, 2), dtype=np.float32)
    phase_failures = np.zeros((num_pairs,), dtype=np.uint8)

    for pair_idx in range(num_pairs):
        fixed_img = volume_np[pair_idx]
        moving_img = volume_np[pair_idx + frame_gap]

        try:
            shift_x, shift_y = compute_phase_correlation_shift(moving_img, fixed_img)
            phase_shifts[pair_idx] = (shift_x, shift_y)
        except Exception as e:
            print(f"    ⚠️ phase correlation 失败 pair={pair_idx}: {e}，回退到零位移")
            phase_failures[pair_idx] = 1

    return phase_shifts, phase_failures


def process_sequence_folder(sequence_dir, output_dir, frame_gap, save_phase_shifts=True, overwrite=False):
    """处理单个序列文件夹并导出为 .npz。"""
    sequence_id = Path(sequence_dir).name
    save_path = output_dir / f"{sequence_id}.npz"

    if save_path.exists() and not overwrite:
        print(f"正在处理序列: {sequence_id} ...")
        print(f"  -> [跳过] 输出已存在: {save_path}")
        return True, 0, 0

    print(f"正在处理序列: {sequence_id} ...")
    image_files = collect_image_files(sequence_dir)

    if not image_files:
        print(f"  -> [跳过] 文件夹为空或无支持的图片: {sequence_dir}")
        return False, 0, 0

    print(f"  -> 排序检查 (前3张): {[Path(f).name for f in image_files[:3]]}")
    if len(image_files) > 3:
        print(f"  -> 排序检查 (后3张): {[Path(f).name for f in image_files[-3:]]}")

    volume_np, kept_files = load_volume(image_files, IMG_SIZE)
    if volume_np is None:
        print("  -> ❌ 处理失败，有效图片数为 0")
        return False, 0, 0

    payload = {
        "vol": volume_np,
        "source_dir": np.array(str(sequence_dir)),
        "source_files": np.array(kept_files),
    }

    phase_pair_count = 0
    if save_phase_shifts and volume_np.shape[0] > frame_gap:
        phase_shifts, phase_failures = compute_offline_phase_shifts(volume_np, frame_gap)
        payload["phase_shifts"] = phase_shifts
        payload["phase_frame_gap"] = np.array(frame_gap, dtype=np.int16)
        payload["phase_failures"] = phase_failures
        phase_pair_count = len(phase_shifts)

    np.savez_compressed(save_path, **payload)
    print(f"  -> ✅ 保存成功: {save_path}")
    print(f"  -> 数据形状: {volume_np.shape} (帧数, 高, 宽)")
    if save_phase_shifts and phase_pair_count > 0:
        print(f"  -> 离线 phase shift: {phase_pair_count} 对 (frame_gap={frame_gap})")

    return True, volume_np.shape[0], phase_pair_count


def parse_args():
    parser = argparse.ArgumentParser(description="将原始序列处理为 .npz，并离线保存 phase correlation shift。")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=resolve_default_input_dir(),
        help="原始序列目录，默认优先使用 data/优质序列-用于配准训练，其次 data/raw",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="输出 .npz 目录",
    )
    parser.add_argument(
        "--frame-gap",
        type=int,
        default=1,
        help="离线保存 phase shift 时使用的帧间距，需与训练时 frame_gap 一致",
    )
    parser.add_argument(
        "--no-phase-shifts",
        action="store_true",
        help="只打包 vol，不离线保存 phase shift",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有输出文件",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    print("========================================")
    print("CCM 数据预处理")
    print("========================================")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    print(f"frame_gap: {args.frame_gap}")
    print(f"离线 phase shift: {'禁用' if args.no_phase_shifts else '启用'}")

    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        print(f"错误: 找不到原始数据目录 {input_dir}")
        return

    subfolders = [folder for folder in input_dir.iterdir() if folder.is_dir()]
    subfolders.sort(key=lambda p: natural_sort_key(p.name))

    if not subfolders:
        print("警告: 输入目录下没有发现子文件夹。请将图片按序列放入子文件夹中。")
        print("例如: data/优质序列-用于配准训练/23/*.tiff")
        return

    processed_sequences = 0
    total_frames = 0
    total_phase_pairs = 0

    for folder in subfolders:
        ok, frame_count, phase_pair_count = process_sequence_folder(
            sequence_dir=folder,
            output_dir=output_dir,
            frame_gap=args.frame_gap,
            save_phase_shifts=not args.no_phase_shifts,
            overwrite=args.overwrite,
        )
        if ok:
            processed_sequences += 1
            total_frames += frame_count
            total_phase_pairs += phase_pair_count

    print("\n========================================")
    print("预处理完成")
    print("========================================")
    print(f"成功处理序列数: {processed_sequences}")
    print(f"总帧数: {total_frames}")
    if not args.no_phase_shifts:
        print(f"离线 phase shift 总数: {total_phase_pairs}")
    print(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()
