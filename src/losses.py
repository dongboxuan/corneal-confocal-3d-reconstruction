"""
Module: losses.py
Description: 自定义损失函数，支持mask以排除黑边区域的影响
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedNCC(nn.Module):
    """
    Masked Normalized Cross-Correlation Loss
    基于mask的归一化互相关损失，用于排除黑边区域
    """
    def __init__(self, win=None, eps=1e-5):
        """
        win: 窗口大小列表 [win_h, win_w]，None表示使用全局NCC
        eps: 防止除零的小常数
        """
        super().__init__()
        self.win = win
        self.eps = eps

    def forward(self, I, J, mask=None):
        """
        I, J: 输入图像 (B, 1, H, W)
        mask: 有效区域mask (B, 1, H, W)，1表示有效区域，0表示黑边
        """
        if mask is None:
            # 如果没有提供mask，使用全1 mask（所有区域都有效）
            mask = torch.ones_like(I)

        # ⚡ 优化：不再强制转换，依赖外部在正确精度下调用
        # 数据应该在autocast外部自动是FP32

        # 只在有效区域计算NCC
        if self.win is None:
            # 全局NCC
            return self._global_ncc(I, J, mask)
        else:
            # 局部NCC（滑动窗口）
            return self._local_ncc(I, J, mask)

    def _global_ncc(self, I, J, mask):
        """全局NCC（在整个有效区域计算）"""
        # 计算有效像素数量
        n = torch.sum(mask, dim=[1, 2, 3], keepdim=True) + self.eps

        # 计算有效区域的均值
        I_mean = torch.sum(I * mask, dim=[1, 2, 3], keepdim=True) / n
        J_mean = torch.sum(J * mask, dim=[1, 2, 3], keepdim=True) / n

        # 减去均值
        I_centered = (I - I_mean) * mask
        J_centered = (J - J_mean) * mask

        # 计算协方差和方差
        cross = torch.sum(I_centered * J_centered, dim=[1, 2, 3])
        I_var = torch.sum(I_centered ** 2, dim=[1, 2, 3]) + self.eps
        J_var = torch.sum(J_centered ** 2, dim=[1, 2, 3]) + self.eps

        # NCC
        ncc = cross / torch.sqrt(I_var * J_var)

        # 返回1-NCC（因为要最小化）
        return 1 - torch.mean(ncc)

    def _local_ncc(self, I, J, mask):
        """局部NCC（滑动窗口）"""
        # 获取窗口大小
        win_h, win_w = self.win

        # 创建卷积核（均值滤波）
        kernel = torch.ones(1, 1, win_h, win_w, device=I.device, dtype=torch.float32) / (win_h * win_w)
        padding = (win_h // 2, win_w // 2)

        # 计算局部均值（考虑mask）
        I_masked = I * mask
        J_masked = J * mask

        # 局部和
        I_sum = F.conv2d(I_masked, kernel, padding=padding)
        J_sum = F.conv2d(J_masked, kernel, padding=padding)
        mask_sum = F.conv2d(mask, kernel, padding=padding) + self.eps

        # 局部均值
        I_mean = I_sum / mask_sum
        J_mean = J_sum / mask_sum

        # 减去均值
        I_centered = (I - I_mean) * mask
        J_centered = (J - J_mean) * mask

        # 局部协方差和方差
        cross_sum = F.conv2d(I_centered * J_centered, kernel, padding=padding)
        I_var_sum = F.conv2d(I_centered ** 2, kernel, padding=padding) + self.eps
        J_var_sum = F.conv2d(J_centered ** 2, kernel, padding=padding) + self.eps

        # 局部NCC（使用clamp避免sqrt负数）
        ncc = cross_sum / (torch.sqrt(I_var_sum * J_var_sum) + self.eps)

        # ⚡ 修复：clamp NCC到合理范围，避免极端值
        ncc = torch.clamp(ncc, -1.0, 1.0)

        # 只在有效区域计算平均值
        ncc_masked = ncc * mask
        valid_pixels = torch.sum(mask, dim=[1, 2, 3]) + self.eps
        ncc_mean = torch.sum(ncc_masked, dim=[1, 2, 3]) / valid_pixels

        # 返回1-NCC
        return 1 - torch.mean(ncc_mean)


class MaskedGrad2D(nn.Module):
    """
    Masked 2D Gradient Smoothness Loss
    基于mask的2D梯度平滑损失，用于排除黑边区域
    """
    def __init__(self, penalty='l2'):
        """
        penalty: 'l1' or 'l2'
        """
        super().__init__()
        self.penalty = penalty

    def forward(self, flow, mask=None):
        """
        flow: 形变场 (B, 2, H, W)
        mask: 有效区域mask (B, 1, H, W)
        """
        # ⚡ 优化：不再强制转换，依赖外部在正确精度下调用
        # 数据应该在autocast外部自动是FP32

        if mask is None:
            # 如果没有提供mask，使用全1 mask
            mask = torch.ones(flow.shape[0], 1, flow.shape[2], flow.shape[3], device=flow.device, dtype=flow.dtype)

        # 计算梯度
        dy = torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :])  # (B, 2, H-1, W)
        dx = torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1])  # (B, 2, H, W-1)

        # 对应的mask（边界需要对齐）
        mask_dy = mask[:, :, 1:, :] * mask[:, :, :-1, :]  # (B, 1, H-1, W)
        mask_dx = mask[:, :, :, 1:] * mask[:, :, :, :-1]  # (B, 1, H, W-1)

        # 应用penalty
        if self.penalty == 'l2':
            dy = dy ** 2
            dx = dx ** 2

        # 只在有效区域计算平滑损失
        dy_masked = dy * mask_dy
        dx_masked = dx * mask_dx

        # 计算平均值（只考虑有效区域）
        dy_valid_pixels = torch.sum(mask_dy) + 1e-5
        dx_valid_pixels = torch.sum(mask_dx) + 1e-5

        dy_loss = torch.sum(dy_masked) / dy_valid_pixels
        dx_loss = torch.sum(dx_masked) / dx_valid_pixels

        return dx_loss + dy_loss


class Grad2D(nn.Module):
    """
    原始的2D梯度平滑损失（保持向后兼容）
    """
    def __init__(self, penalty='l2'):
        super().__init__()
        self.penalty = penalty

    def forward(self, flow):
        """
        flow: (B, 2, H, W)
        """
        # 计算梯度
        dy = torch.abs(flow[:, :, 1:, :] - flow[:, :, :-1, :])
        dx = torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1])

        if self.penalty == 'l2':
            dy = dy ** 2
            dx = dx ** 2

        return torch.mean(dx) + torch.mean(dy)


class DiffeomorphicLoss(nn.Module):
    """
    微分同胚约束损失 - 基于Jacobian行列式

    确保形变场的可逆性和物理合理性:
    1. det(J) > 0: 防止折叠 (folding)
    2. det(J) ≈ 1: 防止过度拉伸或压缩

    适用于生物组织配准,如角膜微循环图像
    """
    def __init__(self, penalty_weight=10.0):
        """
        penalty_weight: 折叠惩罚的权重 (det<0时的额外惩罚)
        """
        super().__init__()
        self.penalty_weight = penalty_weight

    def forward(self, flow, mask=None):
        """
        计算Jacobian行列式约束损失

        flow: (B, 2, H, W) - 形变场 [u, v]
        mask: (B, 1, H, W) - 有效区域mask

        Returns:
            scalar tensor - Jacobian约束损失
        """
        # 计算偏导数 (使用前向差分)
        # du/dx, dv/dx: (B, 2, H, W-1)
        dv_dx = flow[:, :, :, 1:] - flow[:, :, :, :-1]
        # du/dy, dv/dy: (B, 2, H-1, W)
        dv_dy = flow[:, :, 1:, :] - flow[:, :, :-1, :]

        # 对齐尺寸到 (B, H-1, W-1)
        du_dx = dv_dx[:, 0, :-1, :]  # (B, H-1, W-1)
        du_dy = dv_dy[:, 0, :, :-1]  # (B, H-1, W-1)
        dv_dx = dv_dx[:, 1, :-1, :]  # (B, H-1, W-1)
        dv_dy = dv_dy[:, 1, :, :-1]  # (B, H-1, W-1)

        # 计算Jacobian矩阵的行列式
        # 形变场: φ(x) = x + flow(x)
        # Jacobian: J = I + ∇flow = [[1+du/dx, du/dy], [dv/dx, 1+dv/dy]]
        # det(J) = (1+du/dx)(1+dv/dy) - du/dy * dv/dx
        det = (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx

        # 处理mask (如果提供)
        if mask is not None:
            # 对齐mask尺寸到 (B, 1, H-1, W-1)
            mask_aligned = mask[:, :, :-1, :-1] * mask[:, :, 1:, :-1] * \
                          mask[:, :, :-1, 1:] * mask[:, :, 1:, 1:]
            mask_aligned = mask_aligned.squeeze(1)  # (B, H-1, W-1)

            # 只在有效区域计算
            det_masked = det * mask_aligned
            valid_pixels = torch.sum(mask_aligned) + 1e-5
        else:
            det_masked = det
            valid_pixels = det.numel()

        # 损失项1: 防止过度变形 (det偏离1)
        # 使用L2距离,鼓励det接近1 (体积保持)
        deviation_loss = torch.sum((det_masked - 1.0) ** 2) / valid_pixels

        # 损失项2: 强烈惩罚折叠 (det < 0)
        # 折叠在生物组织中是不可能的
        folding_penalty = torch.relu(-det_masked)  # 只惩罚负值
        folding_loss = torch.sum(folding_penalty) / valid_pixels * self.penalty_weight

        return deviation_loss + folding_loss

    def get_jacobian_stats(self, flow, mask=None):
        """
        获取Jacobian行列式的统计信息 (用于监控)

        Returns:
            dict: {'mean': float, 'min': float, 'max': float, 'negative_ratio': float}
        """
        with torch.no_grad():
            # 重复上面的计算
            dv_dx = flow[:, :, :, 1:] - flow[:, :, :, :-1]
            dv_dy = flow[:, :, 1:, :] - flow[:, :, :-1, :]

            du_dx = dv_dx[:, 0, :-1, :]
            du_dy = dv_dy[:, 0, :, :-1]
            dv_dx = dv_dx[:, 1, :-1, :]
            dv_dy = dv_dy[:, 1, :, :-1]

            det = (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx

            if mask is not None:
                mask_aligned = mask[:, :, :-1, :-1] * mask[:, :, 1:, :-1] * \
                              mask[:, :, :-1, 1:] * mask[:, :, 1:, 1:]
                mask_aligned = mask_aligned.squeeze(1)
                det_valid = det[mask_aligned > 0.5]
            else:
                det_valid = det.flatten()

            return {
                'mean': det_valid.mean().item(),
                'min': det_valid.min().item(),
                'max': det_valid.max().item(),
                'negative_ratio': (det_valid < 0).float().mean().item() * 100
            }
