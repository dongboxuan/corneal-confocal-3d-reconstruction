"""
Module: dataset.py
Description: PyTorch Dataset 定义，负责成对输出 (Moving, Fixed) 图像。
"""

import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class CCMDataset(Dataset):
    def __init__(self, data_dir, load_to_memory=True, min_frames=2, normalize=True, use_phase_correlation=False, frame_gap=5):
        """
        data_dir: processed .npz 文件所在的目录
        load_to_memory: 是否将数据一次性加载到内存（适用于小数据集）
        min_frames: 最小帧数要求，少于此值的序列将被过滤
        normalize: 是否归一化到 [0, 1] 区间
        use_phase_correlation: 是否使用相位相关进行粗配准预处理
        frame_gap: 帧间距，使用t和t-frame_gap的图像对（默认5帧间距以获得更大位移）
        """
        self.load_to_memory = load_to_memory
        self.normalize = normalize
        self.min_frames = min_frames
        self.use_phase_correlation = use_phase_correlation
        self.frame_gap = frame_gap
        self.mask_threshold = 0.01
        self.sample_pairs = []
        self.phase_cache_mode = 'none'
        self.cached_aligned_moving = None
        self.cached_masks = None
        self.cached_shifts = None
        self.file_metadata = []
        self.offline_shift_file_count = 0
        self.offline_shift_pair_count = 0

        if self.use_phase_correlation:
            from models import phase_correlation_alignment, compute_phase_correlation_shift, apply_shift
            self.phase_align = phase_correlation_alignment
            self.compute_phase_correlation_shift = compute_phase_correlation_shift
            self.apply_shift = apply_shift

        if not os.path.exists(data_dir):
            raise ValueError(f"数据目录不存在: {data_dir}")

        self.file_list = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
        if len(self.file_list) == 0:
            raise ValueError(f"在 {data_dir} 中没有找到 .npz 文件")

        self.data = []
        self.valid_indices = []

        print(f"正在加载数据集，共 {len(self.file_list)} 个序列...")

        for idx, file_path in enumerate(self.file_list):
            try:
                record = self._load_record_from_file(file_path)
                if record is None:
                    continue

                vol = record['vol']
                required_frames = max(self.min_frames, self.frame_gap + 1)
                if vol.shape[0] < required_frames:
                    print(f"警告: {file_path} 帧数不足 ({vol.shape[0]} < {required_frames}，需要至少{self.frame_gap+1}帧)，跳过此文件")
                    continue

                if self.load_to_memory:
                    self.data.append(record)
                else:
                    self.data.append(file_path)
                    self.file_metadata.append({
                        'phase_frame_gap': record['phase_frame_gap'],
                        'has_matching_offline_shift': self._has_matching_offline_shift(record),
                    })

                if self._has_matching_offline_shift(record):
                    self.offline_shift_file_count += 1
                    self.offline_shift_pair_count += vol.shape[0] - self.frame_gap

                self.valid_indices.append(idx)

            except Exception as e:
                print(f"错误: 加载 {file_path} 失败 - {str(e)}，跳过此文件")
                continue

        if len(self.data) == 0:
            raise ValueError("没有成功加载任何有效的数据序列")

        self._build_sample_pairs()
        self.total_pairs = len(self.sample_pairs)

        print(f"成功加载 {len(self.data)} 个序列，共 {self.total_pairs} 对可用帧（帧间距={self.frame_gap}）")

        if self.use_phase_correlation:
            print(
                f"离线 phase shift 可用: {self.offline_shift_file_count}/{len(self.data)} 个序列, "
                f"{self.offline_shift_pair_count}/{self.total_pairs} 个样本对"
            )
            if self.offline_shift_pair_count < self.total_pairs:
                self._build_phase_cache()
            else:
                print("所有样本对都已具备离线 phase shift，跳过在线相位相关缓存")

        self.rng = np.random.RandomState()

    def _load_record_from_file(self, file_path):
        """从 .npz 文件解析 volume 和可选的离线 phase shift。"""
        with np.load(file_path, allow_pickle=False) as loaded_data:
            if 'vol' not in loaded_data:
                print(f"警告: {file_path} 中缺少 'vol' 键，跳过此文件")
                return None

            vol = loaded_data['vol']
            if vol.ndim != 3:
                print(f"警告: {file_path} 数据维度错误 (期望3D，实际{vol.ndim}D)，跳过此文件")
                return None

            if vol.dtype != np.float32:
                vol = vol.astype(np.float32)

            if self.normalize and (vol.min() < -0.1 or vol.max() > 1.1):
                print(f"警告: {file_path} 数据范围异常 [{vol.min():.3f}, {vol.max():.3f}]")

            vol = np.ascontiguousarray(vol)

            phase_shifts = None
            phase_frame_gap = None

            if 'phase_shifts' in loaded_data and 'phase_frame_gap' in loaded_data:
                phase_frame_gap = int(np.asarray(loaded_data['phase_frame_gap']).item())
                raw_phase_shifts = loaded_data['phase_shifts']
                expected_pairs = max(0, vol.shape[0] - phase_frame_gap)

                if raw_phase_shifts.ndim == 2 and raw_phase_shifts.shape == (expected_pairs, 2):
                    phase_shifts = np.ascontiguousarray(raw_phase_shifts.astype(np.float32))
                else:
                    print(
                        f"警告: {file_path} 的 phase_shifts 形状异常 "
                        f"{raw_phase_shifts.shape}，预期 {(expected_pairs, 2)}，将忽略离线 shift"
                    )

        return {
            'vol': vol,
            'phase_shifts': phase_shifts,
            'phase_frame_gap': phase_frame_gap,
        }

    def _load_record(self, vol_idx):
        """根据索引返回标准化后的记录。"""
        if self.load_to_memory:
            return self.data[vol_idx]
        return self._load_record_from_file(self.data[vol_idx])

    def _has_matching_offline_shift(self, record):
        return (
            record is not None
            and record.get('phase_shifts') is not None
            and record.get('phase_frame_gap') == self.frame_gap
        )

    def _get_offline_shift(self, record, frame_idx):
        if not self._has_matching_offline_shift(record):
            return None

        shift_index = frame_idx - self.frame_gap
        phase_shifts = record['phase_shifts']
        if shift_index < 0 or shift_index >= len(phase_shifts):
            return None
        return phase_shifts[shift_index]

    def _build_sample_pairs(self):
        """预构建 (序列索引, 帧索引) 映射。"""
        self.sample_pairs = []

        for vol_idx in range(len(self.data)):
            record = self._load_record(vol_idx)
            if record is None:
                continue

            num_frames = record['vol'].shape[0]
            for frame_idx in range(self.frame_gap, num_frames):
                self.sample_pairs.append((vol_idx, frame_idx))

    def _estimate_full_cache_bytes(self):
        """估算缓存 aligned moving + mask 所需内存。"""
        if self.total_pairs == 0:
            return 0

        sample_record = self._load_record(0)
        height, width = sample_record['vol'].shape[1], sample_record['vol'].shape[2]
        bytes_per_pair = height * width * (4 + 1)
        return self.total_pairs * bytes_per_pair

    def _resolve_phase_cache_mode(self):
        """选择相位相关缓存策略。"""
        env_mode = os.getenv("VXM_PHASE_CACHE_MODE", "auto").strip().lower()
        if env_mode not in {"auto", "full", "shift", "none"}:
            print(f"警告: 未知 VXM_PHASE_CACHE_MODE={env_mode}，将使用 auto")
            env_mode = "auto"

        if env_mode != "auto":
            return env_mode

        if not self.use_phase_correlation:
            return "none"

        max_cache_gb = float(os.getenv("VXM_PHASE_CACHE_MAX_GB", "2.0"))
        estimated_bytes = self._estimate_full_cache_bytes()
        estimated_gb = estimated_bytes / (1024 ** 3)

        if self.load_to_memory and estimated_gb <= max_cache_gb:
            return "full"
        return "shift"

    def _build_phase_cache(self):
        """为未具备离线 shift 的样本构建初始化缓存。"""
        self.phase_cache_mode = self._resolve_phase_cache_mode()

        if self.phase_cache_mode == 'none':
            print("相位相关缓存: 已禁用，缺失离线 shift 的样本将在线计算")
            return

        estimated_gb = self._estimate_full_cache_bytes() / (1024 ** 3)
        print(
            f"开始构建相位相关缓存: mode={self.phase_cache_mode}, "
            f"预计 full cache 占用约 {estimated_gb:.2f} GB"
        )

        if self.phase_cache_mode == 'full':
            self.cached_aligned_moving = [None] * self.total_pairs
            self.cached_masks = [None] * self.total_pairs
        elif self.phase_cache_mode == 'shift':
            self.cached_shifts = [None] * self.total_pairs

        cached_count = 0
        for pair_idx, (vol_idx, frame_idx) in enumerate(self.sample_pairs):
            record = self._load_record(vol_idx)
            if self._get_offline_shift(record, frame_idx) is not None:
                continue

            volume = record['vol']
            fixed_img = volume[frame_idx - self.frame_gap]
            moving_img = volume[frame_idx]

            if self.phase_cache_mode == 'full':
                aligned_moving, _ = self.phase_align(moving_img, fixed_img)
                self.cached_aligned_moving[pair_idx] = np.ascontiguousarray(aligned_moving.astype(np.float32))
                self.cached_masks[pair_idx] = (aligned_moving > self.mask_threshold).astype(np.uint8)
            elif self.phase_cache_mode == 'shift':
                shift_x, shift_y = self.compute_phase_correlation_shift(moving_img, fixed_img)
                self.cached_shifts[pair_idx] = (float(shift_x), float(shift_y))

            cached_count += 1
            if cached_count % 500 == 0:
                print(f"  相位相关缓存进度: {cached_count} 个缺失样本已缓存")

        print(f"相位相关缓存构建完成，共缓存 {cached_count} 个缺失离线 shift 的样本")

    def __len__(self):
        return self.total_pairs

    def __getitem__(self, idx):
        vol_idx, frame_idx = self.sample_pairs[idx]

        try:
            record = self._load_record(vol_idx)
        except Exception as e:
            print(f"错误: 动态加载失败 - {str(e)}")
            return (
                torch.zeros((1, 512, 512)),
                torch.zeros((1, 512, 512)),
                torch.zeros((1, 512, 512))
            )

        volume = record['vol']
        fixed_img = volume[frame_idx - self.frame_gap]
        moving_img = volume[frame_idx]

        if self.use_phase_correlation:
            offline_shift = self._get_offline_shift(record, frame_idx)

            if offline_shift is not None:
                shift_x, shift_y = offline_shift
                moving_img = self.apply_shift(moving_img, shift_x, shift_y, mode='constant', cval=0.0)
                mask = (moving_img > self.mask_threshold).astype(np.float32)
            elif self.phase_cache_mode == 'full' and self.cached_aligned_moving is not None and self.cached_aligned_moving[idx] is not None:
                moving_img = self.cached_aligned_moving[idx]
                mask = self.cached_masks[idx].astype(np.float32)
            elif self.phase_cache_mode == 'shift' and self.cached_shifts is not None and self.cached_shifts[idx] is not None:
                shift_x, shift_y = self.cached_shifts[idx]
                moving_img = self.apply_shift(moving_img, shift_x, shift_y, mode='constant', cval=0.0)
                mask = (moving_img > self.mask_threshold).astype(np.float32)
            else:
                try:
                    aligned_moving, _ = self.phase_align(moving_img, fixed_img)
                    moving_img = aligned_moving
                except Exception as e:
                    print(f"警告: 相位相关失败 - {str(e)}，使用原始图像")
                mask = (moving_img > self.mask_threshold).astype(np.float32)
        else:
            mask = (moving_img > self.mask_threshold).astype(np.float32)

        fixed_img = fixed_img[np.newaxis, ...]
        moving_img = moving_img[np.newaxis, ...]
        mask = mask[np.newaxis, ...]

        fixed_img = np.ascontiguousarray(fixed_img)
        moving_img = np.ascontiguousarray(moving_img)
        mask = np.ascontiguousarray(mask)

        return (
            torch.from_numpy(moving_img),
            torch.from_numpy(fixed_img),
            torch.from_numpy(mask),
        )
