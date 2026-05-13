"""
Module: test.py
Description: 使用训练好的模型进行测试和可视化

==================== 快速使用指南 ====================

1. 在下方配置区域修改参数
2. 直接运行: python src/test.py

示例:
  # 全数据集测试
  TEST_MODE = "all"
  NUM_SAMPLES = 20

  # 单patient测试
  TEST_MODE = "single"
  PATIENT_ID = "01"
  NUM_SAMPLES = 15

详细说明见: TEST_USAGE.md

====================================================
"""

import os
# --- 关键修改:强制使用 PyTorch 后端 ---
# 这两行必须放在 import voxelmorph 之前！
os.environ['VXM_BACKEND'] = 'pytorch'
os.environ['NEURITE_BACKEND'] = 'pytorch'

import torch
import numpy as np
import matplotlib.pyplot as plt
import json
from models import get_vxm_model
from dataset import CCMDataset

# ==================== 配置区域 ====================
# 在这里直接修改参数,然后直接运行: python src/test.py

# 路径配置
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# 测试模式配置
TEST_MODE = "sequence"  # "all": 全数据集测试, "single": 单patient测试, "sequence": 连续序列测试
PATIENT_ID = "01"  # 当TEST_MODE="single"时,指定要测试的patient ID (例如: "01", "02", 或 1, 2)
NUM_SAMPLES = 43   # 测试样本数量

# 连续序列测试配置 (当TEST_MODE="sequence"时使用)
SEQUENCE_DIR = os.path.join(PROJECT_ROOT, "input_sequences", "example_sequence")  # 序列图像文件夹路径
SEQUENCE_START_IDX = 1   # 起始图像索引 (从1开始)
SEQUENCE_END_IDX = 2     # 结束图像索引
SAVE_REGISTERED_IMAGES = True  # 是否保存配准后的单独图像（用于三维重建）


# 配准策略配置
REGISTRATION_STRATEGY = "bidirectional"  # 配准策略:
                                   # "sequential": 顺序配准 (I1←I2, I2←I3, ...) - 会累积误差
                                   # "template": 固定参考帧 (所有图像→参考帧) - 推荐，无累积误差
                                   # "bidirectional": 双向顺序配准 - 从中间锚点向两侧配准，减少累积误差
TEMPLATE_INDEX = "middle"  # 参考帧选择: "first", "middle", "last", 或具体索引数字
                          # "middle": 使用中间帧（推荐，通常质量较好）
                          # 对于 "bidirectional" 模式，这个参数指定不动的锚点帧

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_model.pt")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "manual_sequence_test")

# 固定测试集索引文件（所有实验共享）
TEST_INDICES_FILE = os.path.join(PROJECT_ROOT, "data", "test_indices.json")

TEST_FRAME_GAP = 1  # 测试用相邻帧

# ==================== 配置区域结束 ====================


def load_model(model_path, device='cuda'):
    """加载训练好的模型"""
    # 创建模型
    model = get_vxm_model(img_size=512, int_steps=7)

    # 加载权重
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    model.to(device)
    model.eval()

    print(f"✓ 模型加载成功!")
    print(f"  训练轮数: {checkpoint['epoch']}")
    print(f"  验证损失: {checkpoint['val_loss']:.6f}")

    return model


def visualize_registration(moving, fixed, moved, flow, save_path=None):
    """可视化配准结果 - 使用伪彩色叠加"""
    # 转换为numpy并去除batch和channel维度
    moving_np = moving.cpu().numpy()[0, 0]
    fixed_np = fixed.cpu().numpy()[0, 0]
    moved_np = moved.cpu().numpy()[0, 0]
    flow_np = flow.cpu().numpy()[0]  # (2, H, W)

    # 处理可能存在的黑边问题（相位相关平移产生的填充区域）
    # 创建有效区域掩码（排除黑边，阈值设为0.01以容忍浮点误差）
    mask_moving = moving_np > 0.01
    mask_fixed = fixed_np > 0.01
    mask_moved = moved_np > 0.01

    # 只计算输入图像（moving和fixed）有效区域的统计信息
    # 不使用moved（网络输出）来计算归一化范围
    if mask_moving.sum() > 0:
        moving_valid_min = moving_np[mask_moving].min()
        moving_valid_max = moving_np[mask_moving].max()
    else:
        moving_valid_min, moving_valid_max = 0, 1

    if mask_fixed.sum() > 0:
        fixed_valid_min = fixed_np[mask_fixed].min()
        fixed_valid_max = fixed_np[mask_fixed].max()
    else:
        fixed_valid_min, fixed_valid_max = 0, 1

    # 使用全局有效范围进行归一化（排除黑边影响）
    # 注意：只基于输入图像（moving和fixed）计算范围，不包含moved（网络输出）
    global_min = min(moving_valid_min, fixed_valid_min)
    global_max = max(moving_valid_max, fixed_valid_max)

    # 归一化到[0,1]，保持相对亮度关系
    def normalize_with_mask(img, mask, vmin, vmax):
        """归一化有效区域，黑边保持为0"""
        normalized = np.zeros_like(img)
        if vmax > vmin and mask.sum() > 0:
            normalized[mask] = np.clip((img[mask] - vmin) / (vmax - vmin), 0, 1)
        return normalized

    moving_norm = normalize_with_mask(moving_np, mask_moving, global_min, global_max)
    fixed_norm = normalize_with_mask(fixed_np, mask_fixed, global_min, global_max)
    moved_norm = normalize_with_mask(moved_np, mask_moved, global_min, global_max)

    # 创建伪彩色叠加图
    # 配准前: Moving(红) + Fixed(绿) → 重叠处为黄色
    overlay_before = np.zeros((*moving_norm.shape, 3))
    overlay_before[:, :, 0] = moving_norm  # 红色通道: moving
    overlay_before[:, :, 1] = fixed_norm   # 绿色通道: fixed
    overlay_before[:, :, 2] = 0            # 蓝色通道: 0

    # 配准后: Moved(红) + Fixed(绿) → 重叠处为黄色,理想情况全黄
    overlay_after = np.zeros((*moved_norm.shape, 3))
    overlay_after[:, :, 0] = moved_norm   # 红色通道: moved
    overlay_after[:, :, 1] = fixed_norm   # 绿色通道: fixed
    overlay_after[:, :, 2] = 0            # 蓝色通道: 0

    # 计算差异图
    diff_before = np.abs(moving_np - fixed_np)
    diff_after = np.abs(moved_np - fixed_np)

    # 创建图形 - 3行4列
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))

    # ========== 第一行: 原始图像 ==========
    # 使用归一化后的图像，确保统一的显示范围
    im1 = axes[0, 0].imshow(moving_norm, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('Moving Image', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    plt.colorbar(im1, ax=axes[0, 0], fraction=0.046)

    im2 = axes[0, 1].imshow(fixed_norm, cmap='gray', vmin=0, vmax=1)
    axes[0, 1].set_title('Fixed Image', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046)

    im3 = axes[0, 2].imshow(moved_norm, cmap='gray', vmin=0, vmax=1)
    axes[0, 2].set_title('Registered Image', fontsize=14, fontweight='bold')
    axes[0, 2].axis('off')
    plt.colorbar(im3, ax=axes[0, 2], fraction=0.046)

    # 形变场幅度
    flow_magnitude = np.sqrt(flow_np[0]**2 + flow_np[1]**2)
    im4 = axes[0, 3].imshow(flow_magnitude, cmap='jet')
    axes[0, 3].set_title('Flow Magnitude', fontsize=14, fontweight='bold')
    axes[0, 3].axis('off')
    plt.colorbar(im4, ax=axes[0, 3], fraction=0.046)

    # ========== 第二行: 伪彩色叠加 ==========
    axes[1, 0].imshow(overlay_before)
    axes[1, 0].set_title('Before Registration\n(Red: Moving, Green: Fixed, Yellow: Overlap)',
                         fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(overlay_after)
    axes[1, 1].set_title('After Registration\n(Red: Moved, Green: Fixed, Yellow: Overlap)',
                         fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')

    # 差异图对比
    im_diff_before = axes[1, 2].imshow(diff_before, cmap='hot')
    axes[1, 2].set_title('Difference (Before)', fontsize=14, fontweight='bold')
    axes[1, 2].axis('off')
    plt.colorbar(im_diff_before, ax=axes[1, 2], fraction=0.046)

    im_diff_after = axes[1, 3].imshow(diff_after, cmap='hot')
    axes[1, 3].set_title('Difference (After)', fontsize=14, fontweight='bold')
    axes[1, 3].axis('off')
    plt.colorbar(im_diff_after, ax=axes[1, 3], fraction=0.046)

    # ========== 第三行: 形变场详细信息 ==========
    # Flow Field X方向
    im_flow_x = axes[2, 0].imshow(flow_np[0], cmap='RdBu_r', vmin=-flow_magnitude.max(), vmax=flow_magnitude.max())
    axes[2, 0].set_title('Flow Field (X direction)', fontsize=14, fontweight='bold')
    axes[2, 0].axis('off')
    plt.colorbar(im_flow_x, ax=axes[2, 0], fraction=0.046)

    # Flow Field Y方向
    im_flow_y = axes[2, 1].imshow(flow_np[1], cmap='RdBu_r', vmin=-flow_magnitude.max(), vmax=flow_magnitude.max())
    axes[2, 1].set_title('Flow Field (Y direction)', fontsize=14, fontweight='bold')
    axes[2, 1].axis('off')
    plt.colorbar(im_flow_y, ax=axes[2, 1], fraction=0.046)

    # 棋盘格可视化（另一种常用的配准可视化方法）
    checkerboard_size = 32
    checkerboard_before = create_checkerboard(moving_norm, fixed_norm, checkerboard_size)
    axes[2, 2].imshow(checkerboard_before, cmap='gray')
    axes[2, 2].set_title(f'Checkerboard (Before)\nTile size: {checkerboard_size}px',
                         fontsize=12, fontweight='bold')
    axes[2, 2].axis('off')

    checkerboard_after = create_checkerboard(moved_norm, fixed_norm, checkerboard_size)
    axes[2, 3].imshow(checkerboard_after, cmap='gray')
    axes[2, 3].set_title(f'Checkerboard (After)\nTile size: {checkerboard_size}px',
                         fontsize=12, fontweight='bold')
    axes[2, 3].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ 保存结果到: {save_path}")

    plt.close()


def create_checkerboard(img1, img2, tile_size):
    """创建棋盘格融合图像"""
    h, w = img1.shape
    checkerboard = np.copy(img1)

    # 创建棋盘格掩码
    for i in range(0, h, tile_size):
        for j in range(0, w, tile_size):
            if ((i // tile_size) + (j // tile_size)) % 2 == 0:
                i_end = min(i + tile_size, h)
                j_end = min(j + tile_size, w)
                checkerboard[i:i_end, j:j_end] = img2[i:i_end, j:j_end]

    return checkerboard


def compute_metrics(moving, fixed, moved):
    """计算评价指标"""
    moving_np = moving.cpu().numpy()[0, 0]
    fixed_np = fixed.cpu().numpy()[0, 0]
    moved_np = moved.cpu().numpy()[0, 0]

    # MSE (Mean Squared Error)
    mse_before = np.mean((moving_np - fixed_np) ** 2)
    mse_after = np.mean((moved_np - fixed_np) ** 2)

    # MAE (Mean Absolute Error)
    mae_before = np.mean(np.abs(moving_np - fixed_np))
    mae_after = np.mean(np.abs(moved_np - fixed_np))

    # NCC (Normalized Cross Correlation)
    def ncc(img1, img2):
        img1_mean = np.mean(img1)
        img2_mean = np.mean(img2)
        numerator = np.sum((img1 - img1_mean) * (img2 - img2_mean))
        denominator = np.sqrt(np.sum((img1 - img1_mean)**2) * np.sum((img2 - img2_mean)**2))
        return numerator / (denominator + 1e-10)

    ncc_before = ncc(moving_np, fixed_np)
    ncc_after = ncc(moved_np, fixed_np)

    return {
        'mse_before': mse_before,
        'mse_after': mse_after,
        'mae_before': mae_before,
        'mae_after': mae_after,
        'ncc_before': ncc_before,
        'ncc_after': ncc_after
    }


def load_or_create_test_indices(num_samples, dataset_size):
    """加载或创建固定的测试索引

    Args:
        num_samples: 需要的测试样本数量
        dataset_size: 数据集总大小

    Returns:
        test_indices: 测试样本索引列表
    """
    if os.path.exists(TEST_INDICES_FILE):
        # 加载已保存的测试索引
        with open(TEST_INDICES_FILE, 'r', encoding='utf-8') as f:
            saved_data = json.load(f)
            test_indices = saved_data['indices']
            print(f"✓ 加载已保存的测试索引: {TEST_INDICES_FILE}")
            print(f"  测试样本数: {len(test_indices)}")
            print(f"  创建时间: {saved_data.get('created_at', 'unknown')}")

            # 验证索引有效性
            if max(test_indices) >= dataset_size:
                print(f"⚠️  警告: 保存的索引超出当前数据集范围，将重新生成")
                test_indices = None
            elif len(test_indices) != num_samples:
                print(f"⚠️  警告: 保存的样本数({len(test_indices)})与请求数({num_samples})不匹配")
                print(f"  将使用前{min(len(test_indices), num_samples)}个样本")
                test_indices = test_indices[:num_samples]
    else:
        test_indices = None

    if test_indices is None:
        # 创建新的随机索引
        import random
        from datetime import datetime

        random.seed(42)  # 固定随机种子以便复现
        test_indices = random.sample(range(dataset_size), min(num_samples, dataset_size))

        # 保存索引
        save_data = {
            'indices': test_indices,
            'num_samples': len(test_indices),
            'dataset_size': dataset_size,
            'created_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'note': 'Fixed test set for fair comparison across experiments'
        }

        os.makedirs(os.path.dirname(TEST_INDICES_FILE), exist_ok=True)
        with open(TEST_INDICES_FILE, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=4, ensure_ascii=False)

        print(f"✓ 创建并保存新的测试索引: {TEST_INDICES_FILE}")
        print(f"  测试样本数: {len(test_indices)}")

    return test_indices


def test_on_dataset(model, dataset, device, num_samples=20):
    """在数据集上测试"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"在测试集上评估 (共{num_samples}个样本)")
    print(f"{'='*60}\n")

    # 加载或创建固定的测试索引
    test_indices = load_or_create_test_indices(num_samples, len(dataset))
    actual_num_samples = len(test_indices)

    all_metrics = {
        'mse_before': [],
        'mse_after': [],
        'mae_before': [],
        'mae_after': [],
        'ncc_before': [],
        'ncc_after': []
    }

    with torch.no_grad():
        for i, sample_idx in enumerate(test_indices):
            moving, fixed, mask = dataset[sample_idx]
            moving = moving.unsqueeze(0).to(device).float()
            fixed = fixed.unsqueeze(0).to(device).float()

            # 前向传播
            moved, flow = model(moving, fixed)

            # 计算指标
            metrics = compute_metrics(moving, fixed, moved)

            for key in all_metrics:
                all_metrics[key].append(metrics[key])

            # 可视化并保存（文件名包含实际索引以便追踪）
            save_path = os.path.join(OUTPUT_DIR, f"sample_{i+1:03d}_idx{sample_idx}.png")
            visualize_registration(moving, fixed, moved, flow, save_path)

            # 打印单个样本结果
            print(f"样本 {i+1}/{actual_num_samples} (数据集索引: {sample_idx}):")
            print(f"  MSE:  {metrics['mse_before']:.6f} → {metrics['mse_after']:.6f} "
                  f"(改善: {(1 - metrics['mse_after']/metrics['mse_before'])*100:.2f}%)")
            print(f"  MAE:  {metrics['mae_before']:.6f} → {metrics['mae_after']:.6f} "
                  f"(改善: {(1 - metrics['mae_after']/metrics['mae_before'])*100:.2f}%)")
            print(f"  NCC:  {metrics['ncc_before']:.6f} → {metrics['ncc_after']:.6f} "
                  f"(改善: {(metrics['ncc_after'] - metrics['ncc_before'])*100:.2f}%)\n")

    # 计算平均指标
    print(f"\n{'='*60}")
    print(f"平均评价指标")
    print(f"{'='*60}\n")

    avg_metrics = {key: np.mean(values) for key, values in all_metrics.items()}

    print(f"MSE:  {avg_metrics['mse_before']:.6f} → {avg_metrics['mse_after']:.6f} "
          f"(平均改善: {(1 - avg_metrics['mse_after']/avg_metrics['mse_before'])*100:.2f}%)")
    print(f"MAE:  {avg_metrics['mae_before']:.6f} → {avg_metrics['mae_after']:.6f} "
          f"(平均改善: {(1 - avg_metrics['mae_after']/avg_metrics['mae_before'])*100:.2f}%)")
    print(f"NCC:  {avg_metrics['ncc_before']:.6f} → {avg_metrics['ncc_after']:.6f} "
          f"(平均改善: {(avg_metrics['ncc_after'] - avg_metrics['ncc_before'])*100:.2f}%)")

    # 保存指标到文件
    metrics_file = os.path.join(OUTPUT_DIR, "metrics.txt")
    with open(metrics_file, 'w', encoding='utf-8') as f:
        f.write("平均评价指标\n")
        f.write("="*60 + "\n\n")
        f.write(f"MSE Before:  {avg_metrics['mse_before']:.6f}\n")
        f.write(f"MSE After:   {avg_metrics['mse_after']:.6f}\n")
        f.write(f"MSE 改善:    {(1 - avg_metrics['mse_after']/avg_metrics['mse_before'])*100:.2f}%\n\n")

        f.write(f"MAE Before:  {avg_metrics['mae_before']:.6f}\n")
        f.write(f"MAE After:   {avg_metrics['mae_after']:.6f}\n")
        f.write(f"MAE 改善:    {(1 - avg_metrics['mae_after']/avg_metrics['mae_before'])*100:.2f}%\n\n")

        f.write(f"NCC Before:  {avg_metrics['ncc_before']:.6f}\n")
        f.write(f"NCC After:   {avg_metrics['ncc_after']:.6f}\n")
        f.write(f"NCC 改善:    {(avg_metrics['ncc_after'] - avg_metrics['ncc_before'])*100:.2f}%\n")

    print(f"\n✓ 指标已保存到: {metrics_file}")
    print(f"✓ 可视化结果保存在: {OUTPUT_DIR}\n")


def test_single_patient(model, data_dir, patient_id, device, num_samples=10):
    """测试单个patient的数据

    Args:
        model: 训练好的模型
        data_dir: 数据目录
        patient_id: patient编号 (例如: "01", "02", 或 1, 2)
        device: 计算设备
        num_samples: 从该patient中随机抽取的测试样本数
    """
    # 格式化patient_id
    if isinstance(patient_id, int):
        patient_file = f"patient_{patient_id:02d}.npz"
    else:
        # 如果是字符串,确保格式正确
        patient_id_str = patient_id.strip()
        if not patient_id_str.startswith("patient_"):
            patient_file = f"patient_{patient_id_str}.npz"
        else:
            patient_file = f"{patient_id_str}.npz"

    patient_path = os.path.join(data_dir, patient_file)

    # 检查文件是否存在
    if not os.path.exists(patient_path):
        print(f"错误: Patient文件不存在: {patient_path}")
        print(f"可用的patient文件:")
        import glob
        available_files = sorted(glob.glob(os.path.join(data_dir, "patient_*.npz")))
        for f in available_files:
            print(f"  - {os.path.basename(f)}")
        return

    # 加载patient数据
    print(f"\n{'='*60}")
    print(f"测试单个Patient: {os.path.basename(patient_file)}")
    print(f"{'='*60}\n")

    data = np.load(patient_path)
    vol = data['vol']  # (Frames, H, W)
    num_frames = vol.shape[0]

    print(f"Patient信息:")
    print(f"  文件路径: {patient_path}")
    print(f"  帧数: {num_frames}")
    print(f"  图像尺寸: {vol.shape[1]}x{vol.shape[2]}")

    # 使用frame_gap=1生成所有可能的图像对
    frame_gap = 1
    image_pairs = []
    for i in range(frame_gap, num_frames):
        moving_frame = vol[i]
        fixed_frame = vol[i - frame_gap]
        image_pairs.append((i, i - frame_gap, moving_frame, fixed_frame))

    print(f"  可用图像对数量: {len(image_pairs)} (frame_gap={frame_gap})")

    if len(image_pairs) == 0:
        print(f"错误: 该patient的帧数不足,无法生成图像对")
        return

    # 随机选择测试样本
    import random
    random.seed(42)
    test_pairs = random.sample(image_pairs, min(num_samples, len(image_pairs)))
    actual_num_samples = len(test_pairs)

    print(f"  随机选择 {actual_num_samples} 对进行测试\n")

    # 创建输出目录
    patient_output_dir = os.path.join(OUTPUT_DIR, f"patient_{patient_id}")
    os.makedirs(patient_output_dir, exist_ok=True)

    all_metrics = {
        'mse_before': [],
        'mse_after': [],
        'mae_before': [],
        'mae_after': [],
        'ncc_before': [],
        'ncc_after': []
    }

    with torch.no_grad():
        for idx, (moving_idx, fixed_idx, moving_np, fixed_np) in enumerate(test_pairs):


            # 转换为tensor
            moving = torch.from_numpy(moving_np).unsqueeze(0).unsqueeze(0).float().to(device)
            fixed = torch.from_numpy(fixed_np).unsqueeze(0).unsqueeze(0).float().to(device)

            # 前向传播
            moved, flow = model(moving, fixed)

            # 计算指标
            metrics = compute_metrics(moving, fixed, moved)

            for key in all_metrics:
                all_metrics[key].append(metrics[key])

            # 可视化并保存
            save_path = os.path.join(patient_output_dir,
                                    f"pair_{idx+1:03d}_frame{moving_idx}to{fixed_idx}.png")
            visualize_registration(moving, fixed, moved, flow, save_path)

            # 打印单个样本结果
            print(f"图像对 {idx+1}/{actual_num_samples} (Frame {moving_idx} → {fixed_idx}):")
            print(f"  MSE:  {metrics['mse_before']:.6f} → {metrics['mse_after']:.6f} "
                  f"(改善: {(1 - metrics['mse_after']/metrics['mse_before'])*100:.2f}%)")
            print(f"  MAE:  {metrics['mae_before']:.6f} → {metrics['mae_after']:.6f} "
                  f"(改善: {(1 - metrics['mae_after']/metrics['mae_before'])*100:.2f}%)")
            print(f"  NCC:  {metrics['ncc_before']:.6f} → {metrics['ncc_after']:.6f} "
                  f"(改善: {(metrics['ncc_after'] - metrics['ncc_before'])*100:.2f}%)\n")

    # 计算平均指标
    print(f"\n{'='*60}")
    print(f"Patient {patient_id} - 平均评价指标")
    print(f"{'='*60}\n")

    avg_metrics = {key: np.mean(values) for key, values in all_metrics.items()}

    print(f"MSE:  {avg_metrics['mse_before']:.6f} → {avg_metrics['mse_after']:.6f} "
          f"(平均改善: {(1 - avg_metrics['mse_after']/avg_metrics['mse_before'])*100:.2f}%)")
    print(f"MAE:  {avg_metrics['mae_before']:.6f} → {avg_metrics['mae_after']:.6f} "
          f"(平均改善: {(1 - avg_metrics['mae_after']/avg_metrics['mae_before'])*100:.2f}%)")
    print(f"NCC:  {avg_metrics['ncc_before']:.6f} → {avg_metrics['ncc_after']:.6f} "
          f"(平均改善: {(avg_metrics['ncc_after'] - avg_metrics['ncc_before'])*100:.2f}%)")

    # 保存指标到文件
    metrics_file = os.path.join(patient_output_dir, f"patient_{patient_id}_metrics.txt")
    with open(metrics_file, 'w', encoding='utf-8') as f:
        f.write(f"Patient {patient_id} 评价指标\n")
        f.write("="*60 + "\n\n")
        f.write(f"测试样本数: {actual_num_samples}\n")
        f.write(f"Frame gap: {frame_gap}\n\n")

        f.write(f"MSE Before:  {avg_metrics['mse_before']:.6f}\n")
        f.write(f"MSE After:   {avg_metrics['mse_after']:.6f}\n")
        f.write(f"MSE 改善:    {(1 - avg_metrics['mse_after']/avg_metrics['mse_before'])*100:.2f}%\n\n")

        f.write(f"MAE Before:  {avg_metrics['mae_before']:.6f}\n")
        f.write(f"MAE After:   {avg_metrics['mae_after']:.6f}\n")
        f.write(f"MAE 改善:    {(1 - avg_metrics['mae_after']/avg_metrics['mae_before'])*100:.2f}%\n\n")

        f.write(f"NCC Before:  {avg_metrics['ncc_before']:.6f}\n")
        f.write(f"NCC After:   {avg_metrics['ncc_after']:.6f}\n")
        f.write(f"NCC 改善:    {(avg_metrics['ncc_after'] - avg_metrics['ncc_before'])*100:.2f}%\n")

    print(f"\n✓ 指标已保存到: {metrics_file}")
    print(f"✓ 可视化结果保存在: {patient_output_dir}\n")



def test_sequence(model, sequence_dir, start_idx, end_idx, device):
    """测试连续层切序列的配准效果

    支持两种配准策略:
    1. sequential: 顺序配准 (I1←I2, I2←I3, ...) - 会累积误差
    2. template: 固定参考帧 (所有图像→参考帧) - 无累积误差（推荐）

    Args:
        model: 训练好的模型
        sequence_dir: 序列图像文件夹路径
        start_idx: 起始图像索引 (从1开始)
        end_idx: 结束图像索引
        device: 计算设备
    """
    import glob
    from PIL import Image

    print(f"\n{'='*60}")
    print(f"测试连续层切序列")
    print(f"{'='*60}\n")

    # 检查文件夹是否存在
    if not os.path.exists(sequence_dir):
        print(f"错误: 序列文件夹不存在: {sequence_dir}")
        print(f"请创建文件夹并放入图像文件")
        return

    # 查找所有图像文件 (支持常见格式)
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp']
    all_images = []
    for ext in image_extensions:
        all_images.extend(glob.glob(os.path.join(sequence_dir, ext)))
        all_images.extend(glob.glob(os.path.join(sequence_dir, ext.upper())))

    if len(all_images) == 0:
        print(f"错误: 文件夹中没有找到图像文件")
        print(f"支持的格式: .png, .jpg, .jpeg, .tif, .tiff, .bmp")
        return

    # 去重（避免.tif和.tiff同时匹配导致重复）
    all_images = list(set(all_images))

    # 按时间戳排序 - 处理中文时间格式
    def extract_timestamp(filepath):
        """从文件名中提取时间戳用于排序"""
        import re
        filename = os.path.basename(filepath)

        # 匹配中文时间格式: 2025年12月19日11时19分57秒448毫秒.tiff
        # 提取: 年、月、日、时、分、秒、毫秒
        pattern = r'(\d+)年(\d+)月(\d+)日(\d+)时(\d+)分(\d+)秒(\d+)毫秒'
        match = re.search(pattern, filename)

        if match:
            year, month, day, hour, minute, second, millisecond = map(int, match.groups())
            # 转换为总毫秒数以便排序
            import datetime
            dt = datetime.datetime(year, month, day, hour, minute, second, millisecond * 1000)  # 微秒
            return dt.timestamp()
        else:
            # 如果没有匹配到时间格式,按文件名字符串排序
            return filename

    # 按时间戳排序
    all_images = sorted(all_images, key=extract_timestamp)

    print(f"序列信息:")
    print(f"  文件夹路径: {sequence_dir}")
    print(f"  找到图像数量: {len(all_images)}")
    print(f"  请求范围: 第{start_idx}张 到 第{end_idx}张")

    # 验证索引范围
    if start_idx < 1 or end_idx > len(all_images):
        print(f"\n错误: 索引超出范围!")
        print(f"  有效范围: 1 到 {len(all_images)}")
        print(f"  请求范围: {start_idx} 到 {end_idx}")
        return

    if start_idx >= end_idx:
        print(f"\n错误: 起始索引必须小于结束索引!")
        print(f"  起始索引: {start_idx}")
        print(f"  结束索引: {end_idx}")
        return

    # 选择测试范围 (索引从1开始,转换为从0开始)
    selected_images = all_images[start_idx-1:end_idx]
    num_images = len(selected_images)

    print(f"  实际测试: 第{start_idx}张 到 第{end_idx}张 (共{num_images}张)")

    # 确定配准策略和参考帧
    print(f"\n配准策略:")
    print(f"  方法: {REGISTRATION_STRATEGY}")

    if REGISTRATION_STRATEGY == "template":
        # 确定参考帧索引
        if TEMPLATE_INDEX == "first":
            template_idx = 0
        elif TEMPLATE_INDEX == "middle":
            template_idx = num_images // 2
        elif TEMPLATE_INDEX == "last":
            template_idx = num_images - 1
        elif isinstance(TEMPLATE_INDEX, int):
            template_idx = TEMPLATE_INDEX - start_idx  # 转换为相对索引
            if template_idx < 0 or template_idx >= num_images:
                print(f"⚠️  警告: TEMPLATE_INDEX 超出范围,使用中间帧")
                template_idx = num_images // 2
        else:
            template_idx = num_images // 2

        template_path = selected_images[template_idx]
        template_name = os.path.basename(template_path)
        print(f"  参考帧: 第{template_idx + start_idx}张 - {template_name}")
        print(f"  所有图像将配准到参考帧（避免累积误差）")
        num_pairs = num_images - 1  # 除了参考帧自己，其他都要配准
    elif REGISTRATION_STRATEGY == "bidirectional":
        # 确定锚点帧索引
        if TEMPLATE_INDEX == "first":
            anchor_idx = 0
        elif TEMPLATE_INDEX == "middle":
            anchor_idx = num_images // 2
        elif TEMPLATE_INDEX == "last":
            anchor_idx = num_images - 1
        elif isinstance(TEMPLATE_INDEX, int):
            anchor_idx = TEMPLATE_INDEX - start_idx  # 转换为相对索引
            if anchor_idx < 0 or anchor_idx >= num_images:
                print(f"⚠️  警告: TEMPLATE_INDEX 超出范围,使用中间帧")
                anchor_idx = num_images // 2
        else:
            anchor_idx = num_images // 2

        anchor_path = selected_images[anchor_idx]
        anchor_name = os.path.basename(anchor_path)
        print(f"  锚点帧: 第{anchor_idx + start_idx}张 - {anchor_name} (保持不动)")
        print(f"  左侧向右配准: I{start_idx}→I{start_idx+1}, ..., I{anchor_idx+start_idx-1}→I{anchor_idx+start_idx}")
        print(f"  右侧向左配准: I{start_idx+num_images-1}→I{start_idx+num_images-2}, ..., I{anchor_idx+start_idx+1}→I{anchor_idx+start_idx}")
        print(f"  ✓ 减少累积误差（相比单向顺序配准）")
        num_pairs = num_images - 1  # 除了锚点帧自己，其他都要配准
    else:  # sequential
        print(f"  顺序配准: I1←I2, I2←I3, ...")
        print(f"  ⚠️  注意: 可能存在累积误差")
        num_pairs = num_images - 1

    print(f"  配准对数量: {num_pairs}")
    print(f"\n选中的图像文件:")
    for idx, img_path in enumerate(selected_images, start=start_idx):
        marker = ""
        if REGISTRATION_STRATEGY == "template" and idx - start_idx == template_idx:
            marker = " ⭐ [参考帧]"
        elif REGISTRATION_STRATEGY == "bidirectional" and idx - start_idx == anchor_idx:
            marker = " ⚓ [锚点帧 - 保持不动]"
        print(f"  [{idx}] {os.path.basename(img_path)}{marker}")

    # 创建输出目录
    sequence_output_dir = os.path.join(OUTPUT_DIR, "sequence_test")
    os.makedirs(sequence_output_dir, exist_ok=True)

    # 初始化指标收集
    all_metrics = {
        'mse_before': [],
        'mse_after': [],
        'mae_before': [],
        'mae_after': [],
        'ncc_before': [],
        'ncc_after': []
    }

    print(f"\n{'='*60}")
    print(f"开始配准处理")
    print(f"{'='*60}\n")

    # 存储所有配准结果
    registered_images = {}  # {index: numpy_array} 配准后的图像

    with torch.no_grad():
        if REGISTRATION_STRATEGY == "template":
            # ========== 固定参考帧配准 ==========
            # 先加载参考帧
            template_path = selected_images[template_idx]
            template_img = np.array(Image.open(template_path).convert('L')).astype(np.float32)
            if template_img.max() > 1.0:
                template_img = template_img / 255.0

            # 参考帧不需要配准，直接保存
            registered_images[template_idx] = template_img
            print(f"✓ 参考帧 [{template_idx + start_idx}]: 无需配准\n")

            # 将所有其他图像配准到参考帧
            for i, img_path in enumerate(selected_images):
                if i == template_idx:
                    continue  # 跳过参考帧自己

                moving_name = os.path.basename(img_path)
                template_name = os.path.basename(template_path)

                print(f"配准 [{i + start_idx}]: {moving_name} → 参考帧")

                # 加载moving图像
                try:
                    moving_img = np.array(Image.open(img_path).convert('L')).astype(np.float32)
                except Exception as e:
                    print(f"  ⚠️ 错误: 无法加载图像 - {str(e)}")
                    continue

                # 检查尺寸
                if moving_img.shape != template_img.shape:
                    print(f"  ⚠️ 警告: 图像尺寸不匹配! 跳过...")
                    continue

                # 归一化
                if moving_img.max() > 1.0:
                    moving_img = moving_img / 255.0

                # 转换为tensor
                moving = torch.from_numpy(moving_img).unsqueeze(0).unsqueeze(0).float().to(device)
                fixed = torch.from_numpy(template_img).unsqueeze(0).unsqueeze(0).float().to(device)

                # VoxelMorph配准
                moved, flow = model(moving, fixed)

                # 计算指标
                metrics = compute_metrics(moving, fixed, moved)
                for key in all_metrics:
                    all_metrics[key].append(metrics[key])

                # 保存配准结果
                moved_np = moved.cpu().numpy()[0, 0]
                registered_images[i] = moved_np

                # 可视化并保存
                save_path = os.path.join(sequence_output_dir,
                                        f"pair_{i+1:03d}_{i+start_idx}to_template.png")
                visualize_registration(moving, fixed, moved, flow, save_path)

                # 打印指标
                print(f"  MSE:  {metrics['mse_before']:.6f} → {metrics['mse_after']:.6f} "
                      f"(改善: {(1 - metrics['mse_after']/metrics['mse_before'])*100:.2f}%)")
                print(f"  NCC:  {metrics['ncc_before']:.6f} → {metrics['ncc_after']:.6f}\n")

        elif REGISTRATION_STRATEGY == "bidirectional":
            # ========== 双向顺序配准 ==========
            # 先加载锚点帧
            anchor_path = selected_images[anchor_idx]
            anchor_img = np.array(Image.open(anchor_path).convert('L')).astype(np.float32)
            if anchor_img.max() > 1.0:
                anchor_img = anchor_img / 255.0

            registered_images[anchor_idx] = anchor_img
            print(f"✓ 锚点帧 [{anchor_idx + start_idx}]: 保持不动\n")

            # === 第一阶段: 左侧向右配准 (从anchor_idx-1到0) ===
            if anchor_idx > 0:
                print(f"{'='*60}")
                print(f"第一阶段: 左侧向右配准 (I{start_idx}→I{start_idx+1}, ..., I{anchor_idx+start_idx-1}→I{anchor_idx+start_idx})")
                print(f"{'='*60}\n")

                for i in range(anchor_idx - 1, -1, -1):
                    # moving: i, fixed: i+1 (或上一次配准的结果)
                    moving_path = selected_images[i]
                    moving_name = os.path.basename(moving_path)

                    if i == anchor_idx - 1:
                        fixed_img = anchor_img  # 第一对配准到锚点帧
                        fixed_name = os.path.basename(anchor_path)
                    else:
                        fixed_img = registered_images[i + 1]  # 配准到上一次的结果
                        fixed_name = f"registered_{i+1+start_idx}"

                    print(f"配准 [{i + start_idx}]→[{i + 1 + start_idx}]: {moving_name} → {fixed_name}")

                    # 加载moving图像
                    try:
                        moving_img = np.array(Image.open(moving_path).convert('L')).astype(np.float32)
                    except Exception as e:
                        print(f"  ⚠️ 错误: 无法加载图像 - {str(e)}\n")
                        continue

                    # 归一化
                    if moving_img.max() > 1.0:
                        moving_img = moving_img / 255.0


                    # 检查尺寸
                    if moving_img.shape != fixed_img.shape:
                        print(f"  ⚠️ 警告: 图像尺寸不匹配! 跳过...\n")
                        continue



                    # 转换为tensor
                    moving = torch.from_numpy(moving_img).unsqueeze(0).unsqueeze(0).float().to(device)
                    fixed = torch.from_numpy(fixed_img).unsqueeze(0).unsqueeze(0).float().to(device)

                    # VoxelMorph配准（512x512）
                    moved, flow = model(moving, fixed)

                    # 计算指标
                    metrics = compute_metrics(moving, fixed, moved)
                    for key in all_metrics:
                        all_metrics[key].append(metrics[key])

                    moved_np = moved.cpu().numpy()[0, 0]
                    registered_images[i] = moved_np

                    # 可视化并保存
                    save_path = os.path.join(sequence_output_dir,
                                            f"pair_{i+1:03d}_{i+start_idx}to{i+1+start_idx}_left.png")
                    visualize_registration(moving, fixed, moved, flow, save_path)

                    # 打印指标
                    print(f"  MSE:  {metrics['mse_before']:.6f} → {metrics['mse_after']:.6f} "
                          f"(改善: {(1 - metrics['mse_after']/metrics['mse_before'])*100:.2f}%)")
                    print(f"  NCC:  {metrics['ncc_before']:.6f} → {metrics['ncc_after']:.6f}\n")

            # === 第二阶段: 右侧向左配准 (从anchor_idx+1到num_images-1) ===
            if anchor_idx < num_images - 1:
                print(f"{'='*60}")
                print(f"第二阶段: 右侧向左配准 (I{start_idx+num_images-1}→I{start_idx+num_images-2}, ..., I{anchor_idx+start_idx+1}→I{anchor_idx+start_idx})")
                print(f"{'='*60}\n")

                for i in range(anchor_idx + 1, num_images):
                    # moving: i, fixed: i-1 (或上一次配准的结果)
                    moving_path = selected_images[i]
                    moving_name = os.path.basename(moving_path)

                    if i == anchor_idx + 1:
                        fixed_img = anchor_img  # 第一对配准到锚点帧
                        fixed_name = os.path.basename(anchor_path)
                    else:
                        fixed_img = registered_images[i - 1]  # 配准到上一次的结果
                        fixed_name = f"registered_{i-1+start_idx}"

                    print(f"配准 [{i + start_idx}]→[{i - 1 + start_idx}]: {moving_name} → {fixed_name}")

                    # 加载moving图像
                    try:
                        moving_img = np.array(Image.open(moving_path).convert('L')).astype(np.float32)
                    except Exception as e:
                        print(f"  ⚠️ 错误: 无法加载图像 - {str(e)}\n")
                        continue

                    # 归一化
                    if moving_img.max() > 1.0:
                        moving_img = moving_img / 255.0


                    # 检查尺寸
                    if moving_img.shape != fixed_img.shape:
                        print(f"  ⚠️ 警告: 图像尺寸不匹配! 跳过...\n")
                        continue



                    # 转换为tensor
                    moving = torch.from_numpy(moving_img).unsqueeze(0).unsqueeze(0).float().to(device)
                    fixed = torch.from_numpy(fixed_img).unsqueeze(0).unsqueeze(0).float().to(device)

                    # VoxelMorph配准（512x512）
                    moved, flow = model(moving, fixed)

                    # 计算指标
                    metrics = compute_metrics(moving, fixed, moved)
                    for key in all_metrics:
                        all_metrics[key].append(metrics[key])

                    moved_np = moved.cpu().numpy()[0, 0]
                    registered_images[i] = moved_np

                    # 可视化并保存
                    save_path = os.path.join(sequence_output_dir,
                                            f"pair_{i+1:03d}_{i+start_idx}to{i-1+start_idx}_right.png")
                    visualize_registration(moving, fixed, moved, flow, save_path)

                    # 打印指标
                    print(f"  MSE:  {metrics['mse_before']:.6f} → {metrics['mse_after']:.6f} "
                          f"(改善: {(1 - metrics['mse_after']/metrics['mse_before'])*100:.2f}%)")
                    print(f"  NCC:  {metrics['ncc_before']:.6f} → {metrics['ncc_after']:.6f}\n")

        else:
            # ========== 顺序配准（原有逻辑，保持向后兼容）==========
            registered_images[0] = None  # 第一张图像稍后加载

            for i in range(num_pairs):
                pair_idx = i + 1
                moving_path = selected_images[i + 1]  # 后一张
                fixed_path = selected_images[i]       # 前一张 (或之前配准的结果)

                moving_name = os.path.basename(moving_path)
                fixed_name = os.path.basename(fixed_path)

                print(f"配准对 {pair_idx}/{num_pairs}: {moving_name} → {fixed_name}")

                # 加载moving图像
                try:
                    moving_img = np.array(Image.open(moving_path).convert('L')).astype(np.float32)
                except Exception as e:
                    print(f"  ⚠️ 错误: 无法加载图像 - {str(e)}")
                    continue

                # 加载fixed图像（如果是第一对，从文件加载；否则使用上一次的配准结果）
                if i == 0:
                    fixed_img = np.array(Image.open(fixed_path).convert('L')).astype(np.float32)
                    if fixed_img.max() > 1.0:
                        fixed_img = fixed_img / 255.0
                    registered_images[0] = fixed_img  # 保存第一张
                else:
                    fixed_img = registered_images[i]  # 使用上一次配准的结果

                # 检查尺寸
                if moving_img.shape != fixed_img.shape:
                    print(f"  ⚠️ 警告: 图像尺寸不匹配! 跳过...")
                    continue

                # 归一化
                if moving_img.max() > 1.0:
                    moving_img = moving_img / 255.0


                # 转换为tensor
                moving = torch.from_numpy(moving_img).unsqueeze(0).unsqueeze(0).float().to(device)
                fixed = torch.from_numpy(fixed_img).unsqueeze(0).unsqueeze(0).float().to(device)

                # VoxelMorph配准
                moved, flow = model(moving, fixed)

                # 计算指标
                metrics = compute_metrics(moving, fixed, moved)
                for key in all_metrics:
                    all_metrics[key].append(metrics[key])

                # 保存配准结果
                moved_np = moved.cpu().numpy()[0, 0]
                registered_images[i + 1] = moved_np

                # 可视化并保存
                save_path = os.path.join(sequence_output_dir,
                                        f"pair_{pair_idx:03d}_{start_idx+i+1}to{start_idx+i}.png")
                visualize_registration(moving, fixed, moved, flow, save_path)

                # 打印指标
                print(f"  MSE:  {metrics['mse_before']:.6f} → {metrics['mse_after']:.6f} "
                      f"(改善: {(1 - metrics['mse_after']/metrics['mse_before'])*100:.2f}%)")
                print(f"  NCC:  {metrics['ncc_before']:.6f} → {metrics['ncc_after']:.6f}\n")

        # 保存配准后的单独图像（用于三维重建）
        if SAVE_REGISTERED_IMAGES:
            registered_dir = os.path.join(sequence_output_dir, "registered_images")
            os.makedirs(registered_dir, exist_ok=True)
            print(f"💾 保存配准图像到: {registered_dir}\n")

            for idx in sorted(registered_images.keys()):
                img_np = registered_images[idx]


                save_path = os.path.join(registered_dir, f"registered_{idx+start_idx:03d}.png")

                # 转换为0-255并保存
                from PIL import Image
                img_save = (img_np * 255).astype(np.uint8)
                Image.fromarray(img_save).save(save_path)


    # 计算平均指标
    print(f"\n{'='*60}")
    print(f"连续序列测试 - 平均评价指标")
    print(f"{'='*60}\n")

    if len(all_metrics['mse_before']) > 0:
        avg_metrics = {key: np.mean(values) for key, values in all_metrics.items()}

        print(f"MSE:  {avg_metrics['mse_before']:.6f} → {avg_metrics['mse_after']:.6f} "
              f"(平均改善: {(1 - avg_metrics['mse_after']/avg_metrics['mse_before'])*100:.2f}%)")
        print(f"MAE:  {avg_metrics['mae_before']:.6f} → {avg_metrics['mae_after']:.6f} "
              f"(平均改善: {(1 - avg_metrics['mae_after']/avg_metrics['mae_before'])*100:.2f}%)")
        print(f"NCC:  {avg_metrics['ncc_before']:.6f} → {avg_metrics['ncc_after']:.6f} "
              f"(平均改善: {(avg_metrics['ncc_after'] - avg_metrics['ncc_before'])*100:.2f}%)")

        # 保存指标到文件
        metrics_file = os.path.join(sequence_output_dir, "sequence_metrics.txt")
        with open(metrics_file, 'w', encoding='utf-8') as f:
            f.write(f"连续序列测试评价指标\n")
            f.write("="*60 + "\n\n")
            f.write(f"序列文件夹: {sequence_dir}\n")
            f.write(f"测试范围: 第{start_idx}张 到 第{end_idx}张\n")
            f.write(f"配准对数量: {num_pairs}\n")
            f.write(f"成功配准: {len(all_metrics['mse_before'])}\n\n")

            f.write(f"MSE Before:  {avg_metrics['mse_before']:.6f}\n")
            f.write(f"MSE After:   {avg_metrics['mse_after']:.6f}\n")
            f.write(f"MSE 改善:    {(1 - avg_metrics['mse_after']/avg_metrics['mse_before'])*100:.2f}%\n\n")

            f.write(f"MAE Before:  {avg_metrics['mae_before']:.6f}\n")
            f.write(f"MAE After:   {avg_metrics['mae_after']:.6f}\n")
            f.write(f"MAE 改善:    {(1 - avg_metrics['mae_after']/avg_metrics['mae_before'])*100:.2f}%\n\n")

            f.write(f"NCC Before:  {avg_metrics['ncc_before']:.6f}\n")
            f.write(f"NCC After:   {avg_metrics['ncc_after']:.6f}\n")
            f.write(f"NCC 改善:    {(avg_metrics['ncc_after'] - avg_metrics['ncc_before'])*100:.2f}%\n")

        print(f"\n✓ 指标已保存到: {metrics_file}")
        print(f"✓ 可视化结果保存在: {sequence_output_dir}\n")

        # 提示配准图像的位置（用于三维重建）
        if SAVE_REGISTERED_IMAGES:
            registered_dir = os.path.join(sequence_output_dir, "registered_images")
            print(f"\n{'='*60}")
            print(f"配准图像已保存（用于三维重建）")
            print(f"{'='*60}")
            print(f"位置: {registered_dir}")
            print(f"数量: {len(all_metrics['mse_before']) + 1} 张")
            print(f"格式: registered_001.png, registered_002.png, ...")
            print(f"\n下一步: 使用这些配准图像进行三维重建")
            print(f"  1. 打开 reconstruction_3d.py 或运行 run_reconstruction.py")
            print(f"  2. 设置 REGISTERED_IMAGES_DIR = r\"{registered_dir}\"")
            print(f"  3. 运行 python run_reconstruction.py --registered-images-dir \"{registered_dir}\"")
            print(f"{'='*60}\n")
    else:
        print(f"⚠️ 没有成功配准的图像对")


def test_single_pair(model, moving_path, fixed_path, device):
    """测试单个图像对"""
    # 加载图像
    moving_data = np.load(moving_path)['vol'][0]  # 取第一帧
    fixed_data = np.load(fixed_path)['vol'][0]

    # 归一化
    moving_data = (moving_data - moving_data.min()) / (moving_data.max() - moving_data.min())
    fixed_data = (fixed_data - fixed_data.min()) / (fixed_data.max() - fixed_data.min())

    # 转换为tensor
    moving = torch.from_numpy(moving_data).unsqueeze(0).unsqueeze(0).float().to(device)
    fixed = torch.from_numpy(fixed_data).unsqueeze(0).unsqueeze(0).float().to(device)

    # 前向传播
    with torch.no_grad():
        moved, flow = model(moving, fixed)

    # 可视化
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, "single_pair_result.png")
    visualize_registration(moving, fixed, moved, flow, save_path)

    # 计算指标
    metrics = compute_metrics(moving, fixed, moved)
    print(f"\n评价指标:")
    print(f"  MSE: {metrics['mse_before']:.6f} → {metrics['mse_after']:.6f}")
    print(f"  MAE: {metrics['mae_before']:.6f} → {metrics['mae_after']:.6f}")
    print(f"  NCC: {metrics['ncc_before']:.6f} → {metrics['ncc_after']:.6f}")


def main():
    """主函数 - 根据配置区域的TEST_MODE选择测试模式"""

    # 检查模型文件是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"错误: 模型文件不存在: {MODEL_PATH}")
        print(f"请先训练模型!")
        return

    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*60}")
    print(f"测试配置")
    print(f"{'='*60}")
    print(f"使用设备: {device}")
    print(f"测试模式: {TEST_MODE}")
    if TEST_MODE == "single":
        print(f"Patient ID: {PATIENT_ID}")
    print(f"测试样本数: {NUM_SAMPLES}")
    print(f"模型路径: {MODEL_PATH}")
    print(f"{'='*60}\n")

    # 加载模型
    model = load_model(MODEL_PATH, device)

    # 根据TEST_MODE选择测试模式
    if TEST_MODE == "single":
        # 单patient测试模式
        print(f"\n{'='*60}")
        print(f"模式: 单Patient测试")
        print(f"{'='*60}\n")
        test_single_patient(model, DATA_DIR, PATIENT_ID, device, num_samples=NUM_SAMPLES)

    elif TEST_MODE == "sequence":
        # 连续序列测试模式
        print(f"\n{'='*60}")
        print(f"模式: 连续序列测试")
        print(f"{'='*60}\n")
        test_sequence(model, SEQUENCE_DIR, SEQUENCE_START_IDX, SEQUENCE_END_IDX, device)

    elif TEST_MODE == "all":
        # 全数据集测试模式
        print(f"\n{'='*60}")
        print(f"模式: 全数据集测试")
        print(f"{'='*60}\n")

        # 加载测试数据集
        print(f"加载测试数据集...")
        print(f"帧间距: {TEST_FRAME_GAP} (测试用相邻帧，评估真实场景性能)")


        test_dataset = CCMDataset(
            data_dir=DATA_DIR,
            load_to_memory=True,
            min_frames=2,
            normalize=True,
            frame_gap=TEST_FRAME_GAP
        )

        # 在数据集上测试
        test_on_dataset(model, test_dataset, device, num_samples=NUM_SAMPLES)

    else:
        print(f"错误: 未知的TEST_MODE: {TEST_MODE}")
        print(f"请设置 TEST_MODE 为 'all', 'single', 或 'sequence'")
        return

    print(f"\n{'='*60}")
    print(f"测试完成!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
