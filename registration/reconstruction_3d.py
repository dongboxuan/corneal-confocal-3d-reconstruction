"""
三维重建脚本 - 角膜共聚焦显微镜图像
从配准后的2D层切序列重建3D体数据

使用说明:
1. 确保已完成图像配准（运行 test.py 的 sequence 模式）
2. 修改下方配置区域的参数
3. 运行: python reconstruction_3d.py

功能:
- 加载配准后的2D图像序列
- 构建3D体数据（考虑各向异性分辨率）
- 多种可视化方式（体绘制、切片查看、3D表面）
- 导出为NIfTI格式（医学影像标准格式）
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import glob

# ==================== 配置区域 ====================

# 输入配准图像目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REGISTERED_IMAGES_DIR = os.path.join(SCRIPT_DIR, "outputs", "example_vxm", "sequence_test", "registered_images")

# 输出目录
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs", "example_3d_reconstruction")

# 图像参数
XY_RESOLUTION = 1.0  # 微米/像素 (x和y方向的分辨率)
Z_SPACING = 2.0      # 微米 (层间距)
IMAGE_SIZE = 512     # 图像尺寸 (像素)

# 可视化选项
VISUALIZE_SLICES = True      # 是否显示三个正交切片
VISUALIZE_VOLUME = True      # 是否进行体绘制
VISUALIZE_3D_SURFACE = True  # 是否显示3D表面
SAVE_NIFTI = True            # 是否保存为NIfTI格式

# ==================== 配置区域结束 ====================


def load_registered_images(image_dir):
    """加载配准后的图像序列

    Args:
        image_dir: 配准图像目录

    Returns:
        images: numpy array (N, H, W) - N张图像
        image_files: 图像文件路径列表
    """
    print(f"\n{'='*60}")
    print(f"加载配准图像")
    print(f"{'='*60}\n")

    # 查找所有图像文件
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff']
    all_images = []
    for ext in image_extensions:
        all_images.extend(glob.glob(os.path.join(image_dir, ext)))

    if len(all_images) == 0:
        raise FileNotFoundError(f"未找到图像文件: {image_dir}")

    # 按文件名排序
    all_images = sorted(all_images)

    print(f"找到 {len(all_images)} 张图像")
    print(f"第一张: {os.path.basename(all_images[0])}")
    print(f"最后一张: {os.path.basename(all_images[-1])}\n")

    # 加载所有图像
    images_list = []
    for img_path in all_images:
        img = np.array(Image.open(img_path).convert('L')).astype(np.float32)
        # 归一化到 [0, 1]
        if img.max() > 1.0:
            img = img / 255.0
        images_list.append(img)

    images = np.stack(images_list, axis=0)  # (N, H, W)

    print(f"✓ 图像加载完成")
    print(f"  形状: {images.shape}")
    print(f"  数据类型: {images.dtype}")
    print(f"  值范围: [{images.min():.3f}, {images.max():.3f}]\n")

    return images, all_images


def build_3d_volume(images, xy_resolution, z_spacing):
    """构建3D体数据

    Args:
        images: numpy array (N, H, W) - N张2D图像
        xy_resolution: float - xy平面分辨率 (微米/像素)
        z_spacing: float - z轴层间距 (微米)

    Returns:
        volume: numpy array (N, H, W) - 3D体数据
        voxel_size: tuple (z, y, x) - 体素尺寸 (微米)
    """
    print(f"\n{'='*60}")
    print(f"构建3D体数据")
    print(f"{'='*60}\n")

    volume = images  # (N, H, W) 对应 (Z, Y, X)
    voxel_size = (z_spacing, xy_resolution, xy_resolution)

    print(f"体数据信息:")
    print(f"  形状: {volume.shape} (Z, Y, X)")
    print(f"  体素尺寸: {voxel_size} 微米 (Z, Y, X)")
    print(f"  物理尺寸:")
    print(f"    X: {volume.shape[2] * xy_resolution:.1f} 微米")
    print(f"    Y: {volume.shape[1] * xy_resolution:.1f} 微米")
    print(f"    Z: {volume.shape[0] * z_spacing:.1f} 微米")
    print(f"  各向异性比例: Z/XY = {z_spacing/xy_resolution:.1f}\n")

    return volume, voxel_size


def visualize_orthogonal_slices(volume, voxel_size, output_dir):
    """可视化三个正交切片（XY, XZ, YZ平面）

    Args:
        volume: numpy array (Z, Y, X) - 3D体数据
        voxel_size: tuple (z, y, x) - 体素尺寸 (微米)
        output_dir: str - 输出目录
    """
    print(f"\n{'='*60}")
    print(f"生成正交切片可视化")
    print(f"{'='*60}\n")

    nz, ny, nx = volume.shape
    z_size, y_size, x_size = voxel_size

    # 选择中间切片
    mid_z = nz // 2
    mid_y = ny // 2
    mid_x = nx // 2

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # XY平面 (轴向切片 - Axial)
    slice_xy = volume[mid_z, :, :]
    im1 = axes[0, 0].imshow(slice_xy, cmap='gray', aspect=x_size/y_size)
    axes[0, 0].set_title(f'XY Plane (Axial) - Z={mid_z}', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel(f'X (pixels)')
    axes[0, 0].set_ylabel(f'Y (pixels)')
    plt.colorbar(im1, ax=axes[0, 0], fraction=0.046)

    # XZ平面 (冠状切片 - Coronal)
    slice_xz = volume[:, mid_y, :]
    im2 = axes[0, 1].imshow(slice_xz, cmap='gray', aspect=x_size/z_size)
    axes[0, 1].set_title(f'XZ Plane (Coronal) - Y={mid_y}', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel(f'X (pixels)')
    axes[0, 1].set_ylabel(f'Z (slices)')
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046)

    # YZ平面 (矢状切片 - Sagittal)
    slice_yz = volume[:, :, mid_x]
    im3 = axes[0, 2].imshow(slice_yz, cmap='gray', aspect=y_size/z_size)
    axes[0, 2].set_title(f'YZ Plane (Sagittal) - X={mid_x}', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel(f'Y (pixels)')
    axes[0, 2].set_ylabel(f'Z (slices)')
    plt.colorbar(im3, ax=axes[0, 2], fraction=0.046)

    # 最大强度投影 (MIP - Maximum Intensity Projection)
    mip_xy = np.max(volume, axis=0)  # 沿Z轴
    im4 = axes[1, 0].imshow(mip_xy, cmap='gray', aspect=x_size/y_size)
    axes[1, 0].set_title('MIP - XY Plane (along Z)', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('X (pixels)')
    axes[1, 0].set_ylabel('Y (pixels)')
    plt.colorbar(im4, ax=axes[1, 0], fraction=0.046)

    mip_xz = np.max(volume, axis=1)  # 沿Y轴
    im5 = axes[1, 1].imshow(mip_xz, cmap='gray', aspect=x_size/z_size)
    axes[1, 1].set_title('MIP - XZ Plane (along Y)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('X (pixels)')
    axes[1, 1].set_ylabel('Z (slices)')
    plt.colorbar(im5, ax=axes[1, 1], fraction=0.046)

    mip_yz = np.max(volume, axis=2)  # 沿X轴
    im6 = axes[1, 2].imshow(mip_yz, cmap='gray', aspect=y_size/z_size)
    axes[1, 2].set_title('MIP - YZ Plane (along X)', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('Y (pixels)')
    axes[1, 2].set_ylabel('Z (slices)')
    plt.colorbar(im6, ax=axes[1, 2], fraction=0.046)

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'orthogonal_slices.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"✓ 正交切片已保存: {save_path}\n")


def visualize_volume_rendering(volume, voxel_size, output_dir):
    """体绘制可视化（使用matplotlib的3D投影）

    Args:
        volume: numpy array (Z, Y, X) - 3D体数据
        voxel_size: tuple (z, y, x) - 体素尺寸 (微米)
        output_dir: str - 输出目录
    """
    print(f"\n{'='*60}")
    print(f"生成体绘制可视化")
    print(f"{'='*60}\n")

    from mpl_toolkits.mplot3d import Axes3D

    nz, ny, nx = volume.shape
    z_size, y_size, x_size = voxel_size

    # 降采样以提高性能（如果数据太大）
    downsample_factor = max(1, max(nx, ny, nz) // 100)
    if downsample_factor > 1:
        print(f"降采样因子: {downsample_factor} (提高渲染性能)")
        volume_ds = volume[::downsample_factor, ::downsample_factor, ::downsample_factor]
    else:
        volume_ds = volume

    # 创建体素网格
    nz_ds, ny_ds, nx_ds = volume_ds.shape

    # 阈值化以提取感兴趣区域
    threshold = np.percentile(volume_ds, 70)  # 使用70%分位数作为阈值
    mask = volume_ds > threshold

    # 创建3D散点图
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 获取非零体素的坐标
    z_coords, y_coords, x_coords = np.where(mask)
    colors = volume_ds[mask]

    # 绘制散点（降采样以提高性能）
    scatter_downsample = max(1, len(x_coords) // 10000)
    scatter = ax.scatter(x_coords[::scatter_downsample],
                        y_coords[::scatter_downsample],
                        z_coords[::scatter_downsample],
                        c=colors[::scatter_downsample],
                        cmap='gray',
                        alpha=0.3,
                        s=1)

    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')
    ax.set_zlabel('Z (slices)')
    ax.set_title('3D Volume Rendering', fontsize=14, fontweight='bold')
    plt.colorbar(scatter, ax=ax, fraction=0.03, pad=0.1)

    save_path = os.path.join(output_dir, 'volume_rendering.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"✓ 体绘制已保存: {save_path}\n")


def save_as_nifti(volume, voxel_size, output_dir):
    """保存为NIfTI格式（医学影像标准格式）

    Args:
        volume: numpy array (Z, Y, X) - 3D体数据
        voxel_size: tuple (z, y, x) - 体素尺寸 (微米)
        output_dir: str - 输出目录
    """
    print(f"\n{'='*60}")
    print(f"保存为NIfTI格式")
    print(f"{'='*60}\n")

    try:
        import nibabel as nib
    except ImportError:
        print("⚠️ 警告: nibabel未安装，无法保存NIfTI格式")
        print("   安装方法: pip install nibabel")
        return

    # 创建NIfTI图像
    # NIfTI使用RAS+坐标系统，需要转换体素尺寸单位为mm
    voxel_size_mm = tuple(v / 1000.0 for v in voxel_size)  # 微米 -> 毫米

    # 重要：将数据范围扩展到0-1000，使3D Slicer更容易识别
    # 原因：Slicer对[0,1]范围的数据默认传递函数不佳
    volume_scaled = (volume * 1000.0).astype(np.float32)

    # 创建仿射矩阵（定义体素到物理空间的映射）
    affine = np.eye(4)
    affine[0, 0] = voxel_size_mm[2]  # X方向
    affine[1, 1] = voxel_size_mm[1]  # Y方向
    affine[2, 2] = voxel_size_mm[0]  # Z方向

    # 创建NIfTI图像对象
    nifti_img = nib.Nifti1Image(volume_scaled, affine)

    # 设置头信息
    nifti_img.header['descrip'] = 'CCM 3D Reconstruction (scaled 0-1000)'
    nifti_img.header['xyzt_units'] = 2  # mm

    # 设置数据范围信息（帮助查看软件正确显示）
    nifti_img.header['cal_min'] = volume_scaled.min()
    nifti_img.header['cal_max'] = volume_scaled.max()

    # 保存标准版本（缩放后）
    save_path = os.path.join(output_dir, 'ccm_volume.nii.gz')
    nib.save(nifti_img, save_path)

    print(f"✓ NIfTI文件已保存: {save_path}")
    print(f"  体素尺寸: {voxel_size_mm} mm")
    print(f"  数据范围: [{volume_scaled.min():.1f}, {volume_scaled.max():.1f}] (已缩放)")
    print(f"  可使用ITK-SNAP、3D Slicer等软件查看")

    # 同时保存原始范围版本（可选）
    save_path_original = os.path.join(output_dir, 'ccm_volume_original.nii.gz')
    nifti_img_original = nib.Nifti1Image(volume.astype(np.float32), affine)
    nifti_img_original.header['descrip'] = 'CCM 3D Reconstruction (original 0-1)'
    nifti_img_original.header['xyzt_units'] = 2
    nib.save(nifti_img_original, save_path_original)
    print(f"  原始范围版本: {save_path_original}\n")


def save_volume_as_numpy(volume, voxel_size, output_dir):
    """保存为NumPy格式（便于后续处理）

    Args:
        volume: numpy array (Z, Y, X) - 3D体数据
        voxel_size: tuple (z, y, x) - 体素尺寸 (微米)
        output_dir: str - 输出目录
    """
    save_path = os.path.join(output_dir, 'ccm_volume.npz')
    np.savez_compressed(save_path,
                       volume=volume,
                       voxel_size=voxel_size,
                       shape=volume.shape)

    print(f"✓ NumPy文件已保存: {save_path}")
    print(f"  加载方法: data = np.load('{save_path}')")
    print(f"           volume = data['volume']")
    print(f"           voxel_size = data['voxel_size']\n")


def main():
    """主函数"""
    print(f"\n{'='*60}")
    print(f"角膜共聚焦显微镜 - 三维重建")
    print(f"{'='*60}\n")

    # 检查输入目录
    if not os.path.exists(REGISTERED_IMAGES_DIR):
        print(f"错误: 配准图像目录不存在: {REGISTERED_IMAGES_DIR}")
        print(f"\n请先运行 test.py 的 sequence 模式完成图像配准!")
        return

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 加载配准图像
    images, image_files = load_registered_images(REGISTERED_IMAGES_DIR)

    # 2. 构建3D体数据
    volume, voxel_size = build_3d_volume(images, XY_RESOLUTION, Z_SPACING)

    # 3. 保存为NumPy格式
    save_volume_as_numpy(volume, voxel_size, OUTPUT_DIR)

    # 4. 可视化
    if VISUALIZE_SLICES:
        visualize_orthogonal_slices(volume, voxel_size, OUTPUT_DIR)

    if VISUALIZE_VOLUME:
        visualize_volume_rendering(volume, voxel_size, OUTPUT_DIR)

    # 5. 保存为NIfTI格式
    if SAVE_NIFTI:
        save_as_nifti(volume, voxel_size, OUTPUT_DIR)

    # 总结
    print(f"\n{'='*60}")
    print(f"三维重建完成!")
    print(f"{'='*60}\n")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"包含文件:")
    print(f"  - ccm_volume.npz (NumPy格式)")
    if SAVE_NIFTI:
        print(f"  - ccm_volume.nii.gz (NIfTI格式)")
    if VISUALIZE_SLICES:
        print(f"  - orthogonal_slices.png (正交切片)")
    if VISUALIZE_VOLUME:
        print(f"  - volume_rendering.png (体绘制)")
    print(f"\n体数据信息:")
    print(f"  形状: {volume.shape} (Z, Y, X)")
    print(f"  体素尺寸: {voxel_size} 微米")
    print(f"  物理尺寸: {volume.shape[2]*voxel_size[2]:.1f} x {volume.shape[1]*voxel_size[1]:.1f} x {volume.shape[0]*voxel_size[0]:.1f} 微米³")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

