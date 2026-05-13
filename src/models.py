"""
Module: models.py
Description: 定义相位相关函数和 VoxelMorph 模型。
"""

import os
# --- 关键修改：强制使用 PyTorch 后端 ---
# 这两行必须放在 import voxelmorph 之前！
os.environ['VXM_BACKEND'] = 'pytorch'
os.environ['NEURITE_BACKEND'] = 'pytorch'

import torch
import torch.nn as nn
import numpy as np
from scipy.ndimage import shift as scipy_shift
import voxelmorph as vxm

# --- 1. 相位相关 (粗配准) ---
def compute_phase_correlation_shift(moving, fixed):
    """
    使用相位相关算法计算两幅图像之间的位移。

    输入:
        moving: numpy array (H, W)
        fixed: numpy array (H, W)
    输出:
        (shift_x, shift_y): 位移量 (像素)
    """
    if moving.shape != fixed.shape:
        raise ValueError(f"图像尺寸不匹配: moving {moving.shape} vs fixed {fixed.shape}")

    # 转换到频域
    f_fixed = np.fft.fft2(fixed)
    f_moving = np.fft.fft2(moving)

    # 计算互功率谱 (优化：只计算一次乘积)
    cross_spectrum = f_fixed * f_moving.conj()
    cross_power = cross_spectrum / (np.abs(cross_spectrum) + 1e-10)

    # 逆变换得到相位相关矩阵
    correlation = np.fft.ifft2(cross_power)
    correlation = np.abs(correlation)

    # 找到峰值位置
    peak_y, peak_x = np.unravel_index(np.argmax(correlation), correlation.shape)

    # 处理周期性边界：转换为实际位移
    shift_y = peak_y if peak_y <= fixed.shape[0] // 2 else peak_y - fixed.shape[0]
    shift_x = peak_x if peak_x <= fixed.shape[1] // 2 else peak_x - fixed.shape[1]

    return shift_x, shift_y


def apply_shift(image, shift_x, shift_y, mode='constant', cval=0.0):
    """
    对图像应用平移变换。

    输入:
        image: numpy array (H, W)
        shift_x, shift_y: 位移量 (像素)
        mode: 边界填充模式 ('constant', 'nearest', 'reflect', 'wrap')
        cval: constant 模式下的填充值
    输出:
        shifted_image: 平移后的图像
    """
    # 注意：scipy.ndimage.shift 的顺序是 (y, x)
    shifted = scipy_shift(image, shift=(shift_y, shift_x), mode=mode, cval=cval, order=1)
    return shifted


def phase_correlation_alignment(moving, fixed):
    """
    使用相位相关进行图像配准（粗配准）。

    输入:
        moving: numpy array (H, W) - 待配准图像
        fixed: numpy array (H, W) - 参考图像
    输出:
        aligned_moving: 对齐后的 moving 图像
        (shift_x, shift_y): 应用的位移量
    """
    # 计算位移
    shift_x, shift_y = compute_phase_correlation_shift(moving, fixed)

    # 应用位移
    aligned_moving = apply_shift(moving, shift_x, shift_y, mode='constant', cval=0.0)

    return aligned_moving, (shift_x, shift_y)


# --- 2. SIFT特征匹配配准 (粗配准) ---
def sift_alignment(moving, fixed, max_features=1000, good_match_ratio=0.75,
                   min_matches=4, ransac_threshold=5.0, use_relaxed_fallback=True,
                   max_scale=1.1, min_scale=0.9, max_rotation_deg=15.0,
                   enforce_transform_limits=True):
    """
    使用SIFT特征匹配进行图像配准（仿射变换）。

    输入:
        moving: numpy array (H, W) - 待配准图像, 范围[0, 1]
        fixed: numpy array (H, W) - 参考图像, 范围[0, 1]
        max_features: 最大特征点数量 (默认1000，增加以获取更多特征点)
        good_match_ratio: Lowe's ratio test阈值 (0-1, 越大越宽松, 默认0.75)
        min_matches: 最小匹配点数量 (默认4)
        ransac_threshold: RANSAC重投影阈值，单位像素 (越大越宽松, 默认5.0)
        use_relaxed_fallback: 如果匹配失败，是否尝试放宽参数重试 (默认True)
        max_scale: 最大允许缩放倍数 (默认1.5，即最大放大到150%)
        min_scale: 最小允许缩放倍数 (默认0.5，即最小缩小到50%)
        max_rotation_deg: 最大允许旋转角度（度数，默认15度）
        enforce_transform_limits: 是否强制执行变换限制 (默认True)
    输出:
        aligned_moving: 对齐后的 moving 图像
        transform_matrix: 2x3仿射变换矩阵
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("SIFT配准需要安装opencv-python: pip install opencv-python")

    # 转换为uint8格式 (SIFT需要)
    moving_uint8 = (moving * 255).astype(np.uint8)
    fixed_uint8 = (fixed * 255).astype(np.uint8)

    # 创建SIFT检测器
    sift = cv2.SIFT_create(nfeatures=max_features)

    # 检测关键点和描述符
    kp1, des1 = sift.detectAndCompute(moving_uint8, None)
    kp2, des2 = sift.detectAndCompute(fixed_uint8, None)

    if des1 is None or des2 is None or len(kp1) < min_matches or len(kp2) < min_matches:
        raise ValueError(f"特征点不足: moving有{len(kp1) if kp1 else 0}个, fixed有{len(kp2) if kp2 else 0}个 (至少需要{min_matches}个)")

    # 使用FLANN匹配器
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)

    # Lowe's ratio test筛选好的匹配
    good_matches = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < good_match_ratio * n.distance:
                good_matches.append(m)

    # 如果好的匹配不足，尝试放宽参数
    relaxed_attempts = []

    if len(good_matches) < min_matches and use_relaxed_fallback:
        # 尝试1: 放宽 Lowe's ratio test (0.75 -> 0.85)
        relaxed_ratio = min(0.85, good_match_ratio + 0.1)
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < relaxed_ratio * n.distance:
                    good_matches.append(m)

        if len(good_matches) >= min_matches:
            relaxed_attempts.append(f"放宽Lowe's ratio: {good_match_ratio:.2f}->{relaxed_ratio:.2f}")

        # 尝试2: 如果还不够，进一步放宽 (0.85 -> 0.95)
        if len(good_matches) < min_matches:
            relaxed_ratio = 0.95
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < relaxed_ratio * n.distance:
                        good_matches.append(m)

            if len(good_matches) >= min_matches:
                relaxed_attempts.append(f"进一步放宽ratio到{relaxed_ratio:.2f}")

    if len(good_matches) < min_matches:
        raise ValueError(f"好的匹配点不足: 只有{len(good_matches)}个 (至少需要{min_matches}个)")

    relaxed_msg = f" [已放宽: {', '.join(relaxed_attempts)}]" if relaxed_attempts else ""

    # 提取匹配点坐标
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # 估计仿射变换矩阵 (使用RANSAC去除外点)
    transform_matrix, mask = cv2.estimateAffinePartial2D(
        src_pts, dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_threshold
    )

    if transform_matrix is None:
        raise ValueError("无法估计变换矩阵")

    # 验证变换矩阵的合理性
    transform_warnings = []
    transform_valid = True

    if enforce_transform_limits:
        # 提取变换矩阵参数
        # transform_matrix = [[a, b, tx], [c, d, ty]]
        # 其中 [a, b; c, d] 是线性变换部分，(tx, ty) 是平移
        a, b, tx = transform_matrix[0]
        c, d, ty = transform_matrix[1]

        # 计算缩放和旋转
        # 缩放: scale_x = sqrt(a^2 + c^2), scale_y = sqrt(b^2 + d^2)
        scale_x = np.sqrt(a**2 + c**2)
        scale_y = np.sqrt(b**2 + d**2)
        avg_scale = (scale_x + scale_y) / 2

        # 旋转角度（度数）
        rotation_rad = np.arctan2(c, a)
        rotation_deg = np.degrees(rotation_rad)

        # 检查缩放是否在合理范围
        if avg_scale > max_scale:
            transform_warnings.append(f"缩放过大: {avg_scale:.2f}x (最大{max_scale}x)")
            transform_valid = False
        elif avg_scale < min_scale:
            transform_warnings.append(f"缩放过小: {avg_scale:.2f}x (最小{min_scale}x)")
            transform_valid = False

        # 检查旋转是否在合理范围
        if abs(rotation_deg) > max_rotation_deg:
            transform_warnings.append(f"旋转过大: {rotation_deg:.1f}° (最大±{max_rotation_deg}°)")
            transform_valid = False

        # 检查是否有过度的剪切变形
        # 剪切程度可以通过 scale_x 和 scale_y 的差异来衡量
        scale_diff_ratio = abs(scale_x - scale_y) / max(scale_x, scale_y)
        if scale_diff_ratio > 0.3:  # 如果x和y方向缩放差异超过30%
            transform_warnings.append(f"剪切变形过大: x={scale_x:.2f}, y={scale_y:.2f}")
            transform_valid = False

        if not transform_valid:
            warning_msg = "; ".join(transform_warnings)
            raise ValueError(f"变换矩阵不合理: {warning_msg}。建议使用相位相关预处理或调整SIFT参数。")

    # 应用仿射变换
    h, w = moving.shape
    aligned_moving = cv2.warpAffine(
        moving, transform_matrix, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0
    )

    # 统计信息
    inliers = np.sum(mask) if mask is not None else len(good_matches)

    # 计算变换统计信息（用于返回）
    a, b, tx = transform_matrix[0]
    c, d, ty = transform_matrix[1]
    scale_x = np.sqrt(a**2 + c**2)
    scale_y = np.sqrt(b**2 + d**2)
    avg_scale = (scale_x + scale_y) / 2
    rotation_deg = np.degrees(np.arctan2(c, a))

    return aligned_moving, {
        'transform_matrix': transform_matrix,
        'num_features_moving': len(kp1),
        'num_features_fixed': len(kp2),
        'num_matches': len(good_matches),
        'num_inliers': int(inliers),
        'relaxed': relaxed_msg if relaxed_attempts else None,
        'scale': avg_scale,
        'rotation_deg': rotation_deg,
        'translation': (tx, ty)
    }


def apply_preprocessing(moving, fixed, method="phase_correlation",
                       fallback_to_phase_correlation=True):
    """
    统一的预处理接口,支持多种方法。

    输入:
        moving: numpy array (H, W) - 待配准图像, 范围[0, 1]
        fixed: numpy array (H, W) - 参考图像, 范围[0, 1]
        method: 预处理方法
            - "none": 不做预处理
            - "phase_correlation": 相位相关
            - "sift": SIFT特征匹配
        fallback_to_phase_correlation: 当SIFT失败时是否降级到相位相关 (默认True)
    输出:
        aligned_moving: 对齐后的moving图像
        info: 预处理信息字典
    """
    if method == "none":
        return moving, {"method": "none", "message": "无预处理"}

    elif method == "phase_correlation":
        try:
            aligned_moving, (shift_x, shift_y) = phase_correlation_alignment(moving, fixed)
            return aligned_moving, {
                "method": "phase_correlation",
                "shift_x": shift_x,
                "shift_y": shift_y,
                "message": f"位移: ({shift_x:.2f}, {shift_y:.2f}) 像素"
            }
        except Exception as e:
            raise RuntimeError(f"相位相关失败: {str(e)}")

    elif method == "sift":
        try:
            aligned_moving, sift_info = sift_alignment(moving, fixed)
            # 构建消息，包含变换信息
            msg = f"匹配: {sift_info['num_inliers']}/{sift_info['num_matches']} inliers, "
            msg += f"缩放: {sift_info['scale']:.2f}x, 旋转: {sift_info['rotation_deg']:.1f}°"

            if sift_info.get('relaxed'):
                msg += sift_info['relaxed']

            return aligned_moving, {
                "method": "sift",
                **sift_info,
                "message": msg
            }
        except Exception as e:
            error_msg = str(e)

            # 如果启用了降级策略，且错误是由于变换不合理导致的
            if fallback_to_phase_correlation and ("变换矩阵不合理" in error_msg or
                                                   "好的匹配点不足" in error_msg or
                                                   "特征点不足" in error_msg):
                print(f"  [WARN] SIFT失败 ({error_msg.split('。')[0]})，降级使用相位相关")
                try:
                    aligned_moving, (shift_x, shift_y) = phase_correlation_alignment(moving, fixed)
                    return aligned_moving, {
                        "method": "phase_correlation (fallback from sift)",
                        "shift_x": shift_x,
                        "shift_y": shift_y,
                        "message": f"位移: ({shift_x:.2f}, {shift_y:.2f}) 像素 [SIFT降级]",
                        "sift_error": error_msg
                    }
                except Exception as fallback_error:
                    raise RuntimeError(f"SIFT配准失败: {error_msg}；相位相关降级也失败: {str(fallback_error)}")
            else:
                raise RuntimeError(f"SIFT配准失败: {error_msg}")

    else:
        raise ValueError(f"未知的预处理方法: {method}. 支持: 'none', 'phase_correlation', 'sift'")


# --- 3. VoxelMorph (精配准) ---
def get_vxm_model(img_size=512, int_steps=7):
    """
    创建 VoxelMorph 配准网络（使用官方 voxelmorph 库的 PyTorch 后端）。

    参数:
        img_size: 输入图像尺寸
        int_steps: 积分步数

    网络结构遵循 VoxelMorph 论文：
    - 编码器: 5层下采样
    - 解码器: 7层 (包含上采样和卷积层)
    - 不对称结构是标准设计
    """
    # 配置 VoxelMorph 网络结构
    # 论文原始配置: enc=[16,32,32,32,32], dec=[32,32,32,32,32,16,16]
    enc_nf = [16, 32, 32, 32, 32]
    dec_nf = [32, 32, 32, 32, 32, 16, 16]

    # 使用官方 voxelmorph.torch.networks.VxmDense
    # 关键参数:
    # - bidir=False: 单向配准 (moving -> fixed)
    # - int_downsize=1: Flow field使用全分辨率 (默认是2，会下采样)
    model = vxm.networks.VxmDense(
        inshape=(img_size, img_size),
        nb_unet_features=[enc_nf, dec_nf],
        int_steps=int_steps,
        int_downsize=1  # ⭐ 关键修复: 使用全分辨率flow field
    )

    # ⭐ 修复: 重新初始化flow layer以获得更大的初始输出
    # 诊断发现默认初始化太小 (std=0.0000097)，导致网络倾向于输出uniform flow
    import torch.nn as nn
    if hasattr(model, 'flow'):
        nn.init.normal_(model.flow.weight, mean=0.0, std=0.01)  # 增大std从~1e-5到0.01
        if model.flow.bias is not None:
            nn.init.zeros_(model.flow.bias)
        print(f"[OK] Flow layer重新初始化: weight_std=0.01")

    return model
