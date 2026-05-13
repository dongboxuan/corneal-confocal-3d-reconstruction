"""Training entrypoint for CCM VoxelMorph."""

import json
import os
import platform
import sys
import time
from datetime import datetime


def is_wsl():
    """Detect whether the current process is running inside WSL."""
    release = platform.uname().release.lower()
    return (
        "microsoft" in release
        or "wsl" in release
        or "WSL_DISTRO_NAME" in os.environ
        or "WSL_INTEROP" in os.environ
    )


IS_WINDOWS = os.name == "nt"
IS_WSL = is_wsl()
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
PLATFORM_NAME = "WSL" if IS_WSL else ("Windows" if IS_WINDOWS else "Linux")


def env_flag(name, default=False):
    """Parse a boolean environment variable."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name, default):
    """Parse an integer environment variable."""
    value = os.getenv(name)
    if value is None:
        return default
    return int(value)


def env_float(name, default):
    """Parse a float environment variable."""
    value = os.getenv(name)
    if value is None:
        return default
    return float(value)


def collect_vxm_env_overrides():
    """Collect active VXM_* environment overrides for startup diagnostics."""
    return {
        key: value
        for key, value in sorted(os.environ.items())
        if key.startswith("VXM_")
    }


# ---------------------------------------------------------------------------
# Platform-aware training parameters
# The Windows defaults are intentionally optimized for direct training on the
# current host instead of reusing the more conservative WSL/Linux defaults.
# Every item can still be overridden with the matching VXM_* environment
# variable.
# ---------------------------------------------------------------------------
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
DEFAULT_MODEL_DIR = os.path.join(PROJECT_ROOT, "experiments", "exp_3_NewData")

DEFAULT_WSL_SAFE_MODE = IS_WSL
DEFAULT_BATCH_SIZE = 4 if DEFAULT_WSL_SAFE_MODE else (16 if IS_WSL else 32)
DEFAULT_LR = 1e-3
DEFAULT_EPOCHS = 200
DEFAULT_VAL_SPLIT = 0.15
DEFAULT_FRAME_GAP = 1

DEFAULT_LOAD_TO_MEMORY = True
DEFAULT_PIN_MEMORY = True
DEFAULT_PERSISTENT_WORKERS = False
DEFAULT_PREFETCH_FACTOR = 2
# Windows 多进程 DataLoader 在当前机器上启动不稳定，默认保持 0 更稳。
DEFAULT_NUM_WORKERS_WINDOWS = 0

DEFAULT_IMG_SIZE = 512
DEFAULT_INT_STEPS = 7
DEFAULT_RANDOM_SEED = 42

DEFAULT_USE_AMP = True
DEFAULT_RESUME_TRAINING = True
DEFAULT_CHECKPOINT_NAME = "last_checkpoint.pt"
DEFAULT_USE_PHASE_CORRELATION = True
DEFAULT_CUDNN_BENCHMARK = True

DEFAULT_LOSS_WEIGHT_SIM = 1.0
DEFAULT_LOSS_WEIGHT_SMOOTH = 0.8
DEFAULT_LOSS_WEIGHT_DIFFEO = 0.1
DEFAULT_DIFFEO_PENALTY_WEIGHT = 10.0
DEFAULT_NCC_WINDOW = [71, 71]
DEFAULT_PROGRESS_PRINT_INTERVAL = 10
DEFAULT_DISABLE_TQDM_ON_WINDOWS = False
DEFAULT_MAX_BATCHES_PER_EPOCH = 0
DEFAULT_DEBUG_BATCH_STAGES = False
DEFAULT_DISABLE_GRAD_CLIP = False


# These variables must be configured before importing numpy/torch.
if IS_WINDOWS:
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
elif IS_WSL:
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "2")

os.environ["VXM_BACKEND"] = "pytorch"
os.environ["NEURITE_BACKEND"] = "pytorch"

WINDOWS_ENV_DEFAULTS = {
    "VXM_BATCH_SIZE": "32",
    "VXM_NUM_WORKERS": "0",
    "VXM_LOAD_TO_MEMORY": "1",
    "VXM_PIN_MEMORY": "1",
    "VXM_PERSISTENT_WORKERS": "0",
    "VXM_PREFETCH_FACTOR": "2",
    "VXM_USE_AMP": "1",
    "VXM_RESUME_TRAINING": "1",
    "VXM_CUDNN_BENCHMARK": "0",
    "VXM_DISABLE_TQDM": "0",
    "VXM_PHASE_CACHE_MODE": "shift",
}


def apply_windows_training_preset():
    """Apply stable Windows defaults unless the user already overrode them."""
    if not IS_WINDOWS or IS_WSL:
        return {}

    applied = {}
    for key, value in WINDOWS_ENV_DEFAULTS.items():
        if key not in os.environ:
            os.environ[key] = value
            applied[key] = value
    return applied


WINDOWS_PRESET_OVERRIDES = apply_windows_training_preset()

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from dataset import CCMDataset
from losses import DiffeomorphicLoss, MaskedGrad2D, MaskedNCC
from models import get_vxm_model


def configure_console_output():
    """Make Windows console output stable for UTF-8 logs."""
    streams = [sys.stdout, sys.stderr]
    for stream in streams:
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


configure_console_output()


WSL_SAFE_MODE = env_flag("VXM_WSL_SAFE_MODE", default=DEFAULT_WSL_SAFE_MODE)
BATCH_SIZE = env_int("VXM_BATCH_SIZE", DEFAULT_BATCH_SIZE)
LR = env_float("VXM_LR", DEFAULT_LR)
EPOCHS = env_int("VXM_EPOCHS", DEFAULT_EPOCHS)
DATA_DIR = os.getenv("VXM_DATA_DIR", DEFAULT_DATA_DIR)
MODEL_DIR = os.getenv("VXM_MODEL_DIR", DEFAULT_MODEL_DIR)
VAL_SPLIT = env_float("VXM_VAL_SPLIT", DEFAULT_VAL_SPLIT)
FRAME_GAP = env_int("VXM_FRAME_GAP", DEFAULT_FRAME_GAP)
LOAD_TO_MEMORY = env_flag("VXM_LOAD_TO_MEMORY", default=DEFAULT_LOAD_TO_MEMORY)
PIN_MEMORY = env_flag("VXM_PIN_MEMORY", default=DEFAULT_PIN_MEMORY)
PERSISTENT_WORKERS = env_flag("VXM_PERSISTENT_WORKERS", default=DEFAULT_PERSISTENT_WORKERS)
PREFETCH_FACTOR = env_int("VXM_PREFETCH_FACTOR", DEFAULT_PREFETCH_FACTOR)

IMG_SIZE = env_int("VXM_IMG_SIZE", DEFAULT_IMG_SIZE)
MODEL_INT_STEPS = env_int("VXM_INT_STEPS", DEFAULT_INT_STEPS)
RANDOM_SEED = env_int("VXM_RANDOM_SEED", DEFAULT_RANDOM_SEED)

USE_AMP = env_flag("VXM_USE_AMP", default=DEFAULT_USE_AMP)
RESUME_TRAINING = env_flag("VXM_RESUME_TRAINING", default=DEFAULT_RESUME_TRAINING)
CHECKPOINT_NAME = os.getenv("VXM_CHECKPOINT_NAME", DEFAULT_CHECKPOINT_NAME)
USE_PHASE_CORRELATION = env_flag("VXM_USE_PHASE_CORRELATION", default=DEFAULT_USE_PHASE_CORRELATION)
CUDNN_BENCHMARK = env_flag("VXM_CUDNN_BENCHMARK", default=DEFAULT_CUDNN_BENCHMARK)

LOSS_WEIGHT_SIM = env_float("VXM_LOSS_WEIGHT_SIM", DEFAULT_LOSS_WEIGHT_SIM)
LOSS_WEIGHT_SMOOTH = env_float("VXM_LOSS_WEIGHT_SMOOTH", DEFAULT_LOSS_WEIGHT_SMOOTH)
LOSS_WEIGHT_DIFFEO = env_float("VXM_LOSS_WEIGHT_DIFFEO", DEFAULT_LOSS_WEIGHT_DIFFEO)
DIFFEO_PENALTY_WEIGHT = env_float("VXM_DIFFEO_PENALTY_WEIGHT", DEFAULT_DIFFEO_PENALTY_WEIGHT)
PROGRESS_PRINT_INTERVAL = env_int("VXM_PROGRESS_PRINT_INTERVAL", DEFAULT_PROGRESS_PRINT_INTERVAL)
DISABLE_TQDM = env_flag("VXM_DISABLE_TQDM", default=IS_WINDOWS and DEFAULT_DISABLE_TQDM_ON_WINDOWS)
MAX_BATCHES_PER_EPOCH = env_int("VXM_MAX_BATCHES_PER_EPOCH", DEFAULT_MAX_BATCHES_PER_EPOCH)
DEBUG_BATCH_STAGES = env_flag("VXM_DEBUG_BATCH_STAGES", default=DEFAULT_DEBUG_BATCH_STAGES)
DISABLE_GRAD_CLIP = env_flag("VXM_DISABLE_GRAD_CLIP", default=DEFAULT_DISABLE_GRAD_CLIP)
ACTIVE_VXM_ENV_OVERRIDES = collect_vxm_env_overrides()


def resolve_num_workers():
    """Choose a conservative DataLoader worker count for the current platform."""
    cpu_count = os.cpu_count() or 4

    env_override = os.getenv("VXM_NUM_WORKERS")
    if env_override is not None:
        return max(0, int(env_override))

    if WSL_SAFE_MODE:
        return 0
    if IS_WINDOWS:
        return min(DEFAULT_NUM_WORKERS_WINDOWS, cpu_count)
    if IS_WSL:
        return min(4, max(2, cpu_count // 4))
    return min(8, max(2, cpu_count // 4))


NUM_WORKERS = resolve_num_workers()


def format_sm(capability):
    return f"sm_{capability[0]}{capability[1]}"


def load_checkpoint_file(checkpoint_path, device):
    """Load a training checkpoint across PyTorch versions."""
    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


def format_progress_postfix(current_loss, avg_loss, sim_loss, smooth_loss, diffeo_loss, batch_time, current_lr=None):
    """Build a compact tqdm postfix for train/validation progress."""
    postfix = {
        "loss": f"{current_loss:.4f}",
        "avg": f"{avg_loss:.4f}",
        "sim": f"{sim_loss:.4f}",
        "smooth": f"{smooth_loss:.4f}",
        "diffeo": f"{diffeo_loss:.4f}",
        "it/s": f"{(1.0 / batch_time) if batch_time > 0 else 0.0:.2f}",
    }
    if current_lr is not None:
        postfix["lr"] = f"{current_lr:.2e}"
    return postfix


def ensure_startup_requirements(device):
    """在真正进入训练前做关键启动检查，尽早失败而不是跑到首个 batch 才崩。"""
    if device != 'cuda':
        print("[WARN] CUDA 不可用，将使用 CPU 训练。")
        return

    capability = torch.cuda.get_device_capability(0)
    required_sm = format_sm(capability)
    arch_list = set(torch.cuda.get_arch_list())
    gpu_name = torch.cuda.get_device_name(0)

    print(f"CUDA 架构检查: GPU={gpu_name}, capability={required_sm}")

    if required_sm not in arch_list:
        raise RuntimeError(
            "当前 PyTorch CUDA 二进制不支持这张 GPU。\n"
            f"  检测到 GPU: {gpu_name} ({required_sm})\n"
            f"  当前 PyTorch 支持的架构: {sorted(arch_list)}\n"
            "请安装支持该 GPU 架构的 PyTorch 版本后再训练。"
        )

    # 额外做一次轻量 CUDA 探测，尽早暴露运行时问题
    probe = torch.zeros(1, device='cuda')
    probe += 1
    del probe

def setup_experiment_dir(model_dir):
    """创建实验目录和日志文件"""
    os.makedirs(model_dir, exist_ok=True)

    # 创建日志目录
    log_dir = os.path.join(model_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # 保存配置
    config = {
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "epochs": EPOCHS,
        "data_dir": DATA_DIR,
        "frame_gap": FRAME_GAP,
        "val_split": VAL_SPLIT,
        "loss_weight_sim": LOSS_WEIGHT_SIM,
        "loss_weight_smooth": LOSS_WEIGHT_SMOOTH,
        "loss_weight_diffeo": LOSS_WEIGHT_DIFFEO,
        "wsl_safe_mode": WSL_SAFE_MODE,
        "load_to_memory": LOAD_TO_MEMORY,
        "pin_memory": PIN_MEMORY,
        "num_workers": NUM_WORKERS,
        "persistent_workers": PERSISTENT_WORKERS,
        "prefetch_factor": PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        "use_amp": USE_AMP,
        "cudnn_benchmark": CUDNN_BENCHMARK,
        "img_size": IMG_SIZE,
        "int_steps": MODEL_INT_STEPS,
        "random_seed": RANDOM_SEED,
        "diffeo_penalty_weight": DIFFEO_PENALTY_WEIGHT,
        "ncc_window": DEFAULT_NCC_WINDOW,
        "phase_cache_mode": os.getenv("VXM_PHASE_CACHE_MODE", "auto"),
        "disable_tqdm": DISABLE_TQDM,
        "max_batches_per_epoch": MAX_BATCHES_PER_EPOCH,
        "disable_grad_clip": DISABLE_GRAD_CLIP,
        "platform": PLATFORM_NAME,
        "windows_preset_applied": bool(WINDOWS_PRESET_OVERRIDES),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    config_path = os.path.join(model_dir, "config.json")
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print(f"实验配置已保存到: {config_path}")
    return log_dir

def save_training_log(log_dir, epoch, train_loss, val_loss, train_metrics, val_metrics):
    """保存训练日志"""
    log_file = os.path.join(log_dir, "training_log.txt")

    with open(log_file, 'a', encoding='utf-8') as f:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"\n[{timestamp}] Epoch {epoch}\n")
        f.write(f"  Train Loss: {train_loss:.6f} (Sim: {train_metrics['sim']:.6f}, Smooth: {train_metrics['smooth']:.6f}, Diffeo: {train_metrics['diffeo']:.6f})\n")
        f.write(f"  Val Loss:   {val_loss:.6f} (Sim: {val_metrics['sim']:.6f}, Smooth: {val_metrics['smooth']:.6f}, Diffeo: {val_metrics['diffeo']:.6f})\n")


def append_runtime_log(log_dir, message):
    """Append a timestamped runtime message for easier hang diagnosis."""
    log_file = os.path.join(log_dir, "runtime_log.txt")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")


def sync_cuda_if_needed(device, log_dir=None, message=None, enabled=False):
    """Synchronize CUDA so debug logs point at the true blocking stage."""
    if enabled and device == 'cuda':
        torch.cuda.synchronize()
    if enabled and log_dir is not None and message is not None:
        append_runtime_log(log_dir, message)


def train():
    # 1. 准备环境
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    log_dir = setup_experiment_dir(MODEL_DIR)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp_enabled = USE_AMP and device == 'cuda'

    ensure_startup_requirements(device)

    if device == 'cuda':
        torch.backends.cudnn.benchmark = CUDNN_BENCHMARK
        if hasattr(torch.backends.cuda.matmul, 'allow_tf32'):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, 'allow_tf32'):
            torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision('high')

    print(f"使用设备: {device}")
    print(f"运行平台: {PLATFORM_NAME}")
    print(f"WSL 安全模式: {WSL_SAFE_MODE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Image size: {IMG_SIZE}")
    print(f"Integration steps: {MODEL_INT_STEPS}")
    print(f"DataLoader workers: {NUM_WORKERS}")
    print(f"Load to memory: {LOAD_TO_MEMORY}")
    print(f"Pin memory: {PIN_MEMORY and device == 'cuda'}")
    print(f"cuDNN benchmark: {CUDNN_BENCHMARK}")
    print(f"Progress print interval: {PROGRESS_PRINT_INTERVAL}")
    print(f"Disable tqdm: {DISABLE_TQDM}")
    print(f"Debug batch stages: {DEBUG_BATCH_STAGES}")
    print(f"Disable grad clip: {DISABLE_GRAD_CLIP}")
    print(f"Phase cache mode: {os.getenv('VXM_PHASE_CACHE_MODE', 'auto')}")
    if WINDOWS_PRESET_OVERRIDES:
        print("Applied Windows training preset:")
        for key, value in WINDOWS_PRESET_OVERRIDES.items():
            print(f"  {key}={value}")
    if MAX_BATCHES_PER_EPOCH > 0:
        print(f"Max batches per epoch: {MAX_BATCHES_PER_EPOCH}")
        print("[WARN] max_batches_per_epoch is active. Training will stop early for debugging.")
        if IS_WINDOWS:
            print("  Clear it in PowerShell with: Remove-Item Env:VXM_MAX_BATCHES_PER_EPOCH")
    if NUM_WORKERS > 0:
        print(f"Persistent workers: {PERSISTENT_WORKERS}")
        print(f"Prefetch factor: {PREFETCH_FACTOR}")
    if ACTIVE_VXM_ENV_OVERRIDES:
        print("Active VXM_* environment overrides:")
        for key, value in ACTIVE_VXM_ENV_OVERRIDES.items():
            print(f"  {key}={value}")
    print(f"OMP/MKL线程: OMP={os.environ.get('OMP_NUM_THREADS', 'default')}, MKL={os.environ.get('MKL_NUM_THREADS', 'default')}")

    # 2. 数据加载 - 使用帧间距以获得更大位移
    
    full_dataset = CCMDataset(
        data_dir=DATA_DIR,
        load_to_memory=LOAD_TO_MEMORY,
        min_frames=2,
        normalize=True,
        use_phase_correlation=USE_PHASE_CORRELATION,
        frame_gap=FRAME_GAP
    )
    print("\n=== 加载数据集 ===")
    print(f"相位相关预处理: {'启用' if USE_PHASE_CORRELATION else '禁用'}")
    print(f"帧间距: {full_dataset.frame_gap} (使用 t 和 t-{full_dataset.frame_gap} 的图像对)")


    # 划分训练集和验证集
    total_size = len(full_dataset)
    val_size = int(total_size * VAL_SPLIT)
    train_size = total_size - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )

    print(f"训练集大小: {train_size}, 验证集大小: {val_size}")

    loader_kwargs = {
        'batch_size': BATCH_SIZE,
        'num_workers': NUM_WORKERS,
        'pin_memory': (device == 'cuda') and PIN_MEMORY
    }
    if NUM_WORKERS > 0:
        loader_kwargs['persistent_workers'] = PERSISTENT_WORKERS
        loader_kwargs['prefetch_factor'] = PREFETCH_FACTOR

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_kwargs
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_kwargs
    )

    # 3. 模型加载
    print("\n=== 初始化模型 ===")
    model = get_vxm_model(img_size=IMG_SIZE, int_steps=MODEL_INT_STEPS)
    model.to(device)
    model.train()

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {total_params:,} (可训练: {trainable_params:,})")

    # 4. 优化器与 Loss
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # 学习率调度器：当验证损失不再下降时降低学习率
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # VoxelMorph 的 Loss：相似性(NCC) + 平滑性(Grad) + 微分同胚约束(Jacobian)
    # 使用支持mask的损失函数，以排除黑边区域的影响
    loss_ncc = MaskedNCC(win=DEFAULT_NCC_WINDOW)
    loss_grad = MaskedGrad2D('l2')  # Masked 2D梯度平滑损失
    loss_diffeo = DiffeomorphicLoss(penalty_weight=DIFFEO_PENALTY_WEIGHT)
    weights = [LOSS_WEIGHT_SIM, LOSS_WEIGHT_SMOOTH, LOSS_WEIGHT_DIFFEO]

    print(f"\nLoss 配置:")
    print(f"  相似性损失 (Masked NCC) 权重: {weights[0]}")
    print(f"  平滑性损失 (Masked Grad) 权重: {weights[1]}")
    print(f"  微分同胚约束 (Jacobian) 权重: {weights[2]}")
    print(f"  Diffeomorphic penalty: {DIFFEO_PENALTY_WEIGHT}")
    print(f"  [OK] 使用 mask 排除黑边区域的影响")
    print(f"  [OK] 使用 Jacobian 行列式约束确保形变的物理合理性")

    # 混合精度训练 - GradScaler
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    if amp_enabled:
        print(f"\n混合精度训练 (AMP) 已启用")
    else:
        print(f"\n混合精度训练 (AMP) 已禁用")

    # 5. 断点续训 - 加载checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    best_epoch = 0

    checkpoint_path = os.path.join(MODEL_DIR, CHECKPOINT_NAME)

    if RESUME_TRAINING and os.path.exists(checkpoint_path):
        print(f"\n=== 从checkpoint恢复训练 ===")
        print(f"加载checkpoint: {checkpoint_path}")

        checkpoint = load_checkpoint_file(checkpoint_path, device)

        # 恢复模型和优化器状态
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # 恢复学习率调度器状态（如果存在）
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # 恢复GradScaler状态（如果存在）
        if 'scaler_state_dict' in checkpoint and amp_enabled:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])

        # 恢复训练进度
        start_epoch = checkpoint['epoch']
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        best_epoch = checkpoint.get('best_epoch', start_epoch)

        print(f"[OK] 成功加载 checkpoint")
        print(f"  恢复到 Epoch {start_epoch}")
        print(f"  当前最佳验证损失: {best_val_loss:.6f} (Epoch {best_epoch})")
        print(f"  当前学习率: {optimizer.param_groups[0]['lr']:.2e}")
    elif RESUME_TRAINING and not os.path.exists(checkpoint_path):
        print(f"\n[WARN] 未找到 checkpoint 文件: {checkpoint_path}")
        print(f"从头开始训练...")
    else:
        print(f"\n=== 从头开始训练 ===")

    # 6. 训练循环
    print("\n=== 开始训练 ===")

    for epoch in range(start_epoch, EPOCHS):
        # ========== 训练阶段 ==========
        model.train()
        total_loss = 0
        total_sim_loss = 0
        total_smooth_loss = 0
        total_diffeo_loss = 0
        num_batches = 0
        total_train_batches = len(train_loader)

        # 创建训练进度条
        train_pbar = tqdm(
            train_loader,
            desc=f'Epoch {epoch+1}/{EPOCHS} [Train]',
            dynamic_ncols=True,
            mininterval=0.2,
            leave=True,
            disable=DISABLE_TQDM,
            smoothing=0.1,
            ascii=IS_WINDOWS,
        )
        print(f"[INFO] Epoch {epoch+1}: train batches = {total_train_batches}")
        append_runtime_log(log_dir, f"Epoch {epoch+1} started with {total_train_batches} training batches")

        for batch_idx, (moving, fixed, mask) in enumerate(train_pbar, start=1):
            batch_start = time.perf_counter()
            if DEBUG_BATCH_STAGES and batch_idx == 1:
                append_runtime_log(log_dir, "train batch 1: fetched from dataloader")
            moving = moving.to(device, non_blocking=(device == 'cuda')).float()
            fixed = fixed.to(device, non_blocking=(device == 'cuda')).float()
            mask = mask.to(device, non_blocking=(device == 'cuda')).float()
            sync_cuda_if_needed(
                device,
                log_dir,
                "train batch 1: moved tensors to device",
                enabled=DEBUG_BATCH_STAGES and batch_idx == 1,
            )

            optimizer.zero_grad(set_to_none=True)
            sync_cuda_if_needed(
                device,
                log_dir,
                "train batch 1: optimizer zero_grad done",
                enabled=DEBUG_BATCH_STAGES and batch_idx == 1,
            )

            # 混合精度训练：仅模型前向传播使用FP16加速
            with torch.amp.autocast('cuda', enabled=amp_enabled):
                # 前向传播（FP16加速）
                y_pred = model(moving, fixed)
                pred_img = y_pred[0]
                flow = y_pred[1]
            sync_cuda_if_needed(
                device,
                log_dir,
                "train batch 1: forward done",
                enabled=DEBUG_BATCH_STAGES and batch_idx == 1,
            )

            # ⚡ 关键优化：在autocast外部计算损失（FP32精度）
            # 这样既保留了模型的FP16加速，又确保损失计算的数值准确性

            # 将黑边区域的flow置零（防止无意义的数值）
            # 注意：mask是(B,1,H,W)，flow是(B,2,H,W)，可以直接broadcast
            flow = flow * mask

            # 计算 Loss（在FP32精度下，避免小数值下溢）
            loss_sim = loss_ncc(fixed, pred_img, mask) * weights[0]
            loss_smooth = loss_grad(flow, mask) * weights[1]
            loss_diffeo_term = loss_diffeo(flow, mask) * weights[2]  # Jacobian约束
            loss = loss_sim + loss_smooth + loss_diffeo_term
            sync_cuda_if_needed(
                device,
                log_dir,
                "train batch 1: loss done",
                enabled=DEBUG_BATCH_STAGES and batch_idx == 1,
            )

            # ⚡ NaN检测和跳过
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"\n[WARN] 检测到 NaN/Inf loss，跳过此 batch")
                print(f"  loss_sim: {loss_sim.item()}, loss_smooth: {loss_smooth.item()}, loss_diffeo: {loss_diffeo_term.item()}")
                print(f"  pred_img range: [{pred_img.min().item():.4f}, {pred_img.max().item():.4f}]")
                print(f"  flow range: [{flow.min().item():.4f}, {flow.max().item():.4f}]")
                optimizer.zero_grad(set_to_none=True)
                continue

            # 反向传播（使用scaler）
            if amp_enabled:
                sync_cuda_if_needed(
                    device,
                    log_dir,
                    "train batch 1: scaler scale start",
                    enabled=DEBUG_BATCH_STAGES and batch_idx == 1,
                )
                scaled_loss = scaler.scale(loss)
                sync_cuda_if_needed(
                    device,
                    log_dir,
                    "train batch 1: scaler scale done",
                    enabled=DEBUG_BATCH_STAGES and batch_idx == 1,
                )
                scaled_loss.backward()
            else:
                loss.backward()
            sync_cuda_if_needed(
                device,
                log_dir,
                "train batch 1: backward done",
                enabled=DEBUG_BATCH_STAGES and batch_idx == 1,
            )

            # 梯度裁剪，防止梯度爆炸
            if amp_enabled:
                scaler.unscale_(optimizer)
                sync_cuda_if_needed(
                    device,
                    log_dir,
                    "train batch 1: scaler unscale done",
                    enabled=DEBUG_BATCH_STAGES and batch_idx == 1,
                )
            if not DISABLE_GRAD_CLIP:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                sync_cuda_if_needed(
                    device,
                    log_dir,
                    "train batch 1: grad clip done",
                    enabled=DEBUG_BATCH_STAGES and batch_idx == 1,
                )

            if amp_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            sync_cuda_if_needed(
                device,
                log_dir,
                "train batch 1: optimizer step done",
                enabled=DEBUG_BATCH_STAGES and batch_idx == 1,
            )

            total_loss += loss.item()
            total_sim_loss += loss_sim.item()
            total_smooth_loss += loss_smooth.item()
            total_diffeo_loss += loss_diffeo_term.item()
            num_batches += 1

            # 更新进度条显示
            batch_time = time.perf_counter() - batch_start
            avg_loss_so_far = total_loss / num_batches
            train_pbar.set_postfix(
                format_progress_postfix(
                    current_loss=loss.item(),
                    avg_loss=avg_loss_so_far,
                    sim_loss=loss_sim.item(),
                    smooth_loss=loss_smooth.item(),
                    diffeo_loss=loss_diffeo_term.item(),
                    batch_time=batch_time,
                    current_lr=optimizer.param_groups[0]['lr'],
                )
            )
            if batch_idx == 1 or batch_idx % PROGRESS_PRINT_INTERVAL == 0:
                progress_msg = (
                    f"[INFO] Epoch {epoch+1} batch {batch_idx}/{total_train_batches} "
                    f"loss={loss.item():.4f} avg={avg_loss_so_far:.4f} "
                    f"time={batch_time:.2f}s lr={optimizer.param_groups[0]['lr']:.2e}"
                )
                print(progress_msg)
                append_runtime_log(log_dir, progress_msg)

            # ⚡ 强制刷新输出，防止缓冲导致的"假卡死"
            sys.stdout.flush()

            if MAX_BATCHES_PER_EPOCH > 0 and batch_idx >= MAX_BATCHES_PER_EPOCH:
                stop_msg = f"[INFO] Early stop after {MAX_BATCHES_PER_EPOCH} training batches for debugging"
                print(stop_msg)
                append_runtime_log(log_dir, stop_msg)
                break

        # 计算平均训练损失
        avg_train_loss = total_loss / num_batches
        avg_train_sim = total_sim_loss / num_batches
        avg_train_smooth = total_smooth_loss / num_batches
        avg_train_diffeo = total_diffeo_loss / num_batches

        train_metrics = {
            'sim': avg_train_sim,
            'smooth': avg_train_smooth,
            'diffeo': avg_train_diffeo
        }

        # ========== 验证阶段 ==========
        model.eval()
        val_total_loss = 0
        val_sim_loss = 0
        val_smooth_loss = 0
        val_diffeo_loss = 0
        val_num_batches = 0
        total_val_batches = len(val_loader)

        # 创建验证进度条
        val_pbar = tqdm(
            val_loader,
            desc=f'Epoch {epoch+1}/{EPOCHS} [Val]  ',
            dynamic_ncols=True,
            mininterval=0.2,
            leave=True,
            disable=DISABLE_TQDM,
            smoothing=0.1,
            ascii=IS_WINDOWS,
        )
        print(f"[INFO] Epoch {epoch+1}: val batches = {total_val_batches}")
        append_runtime_log(log_dir, f"Epoch {epoch+1} validation started with {total_val_batches} batches")

        with torch.no_grad():
            for batch_idx, (moving, fixed, mask) in enumerate(val_pbar, start=1):
                batch_start = time.perf_counter()
                moving = moving.to(device, non_blocking=(device == 'cuda')).float()
                fixed = fixed.to(device, non_blocking=(device == 'cuda')).float()
                mask = mask.to(device, non_blocking=(device == 'cuda')).float()

                # 验证阶段：仅模型前向传播使用autocast
                with torch.amp.autocast('cuda', enabled=amp_enabled):
                    # 前向传播（FP16加速）
                    y_pred = model(moving, fixed)
                    pred_img = y_pred[0]
                    flow = y_pred[1]

                # 在autocast外部计算损失（FP32精度）
                flow = flow * mask

                # 计算损失（FP32精度，确保数值准确）
                sim_loss = loss_ncc(fixed, pred_img, mask) * weights[0]
                smooth_loss = loss_grad(flow, mask) * weights[1]
                diffeo_loss = loss_diffeo(flow, mask) * weights[2]
                batch_loss = sim_loss + smooth_loss + diffeo_loss

                val_total_loss += batch_loss.item()
                val_sim_loss += sim_loss.item()
                val_smooth_loss += smooth_loss.item()
                val_diffeo_loss += diffeo_loss.item()
                val_num_batches += 1

                # 更新进度条
                batch_time = time.perf_counter() - batch_start
                avg_val_loss_so_far = val_total_loss / val_num_batches
                val_pbar.set_postfix(
                    format_progress_postfix(
                        current_loss=batch_loss.item(),
                        avg_loss=avg_val_loss_so_far,
                        sim_loss=sim_loss.item(),
                        smooth_loss=smooth_loss.item(),
                        diffeo_loss=diffeo_loss.item(),
                        batch_time=batch_time,
                    )
                )
                if batch_idx == 1 or batch_idx % PROGRESS_PRINT_INTERVAL == 0:
                    progress_msg = (
                        f"[INFO] Epoch {epoch+1} val batch {batch_idx}/{total_val_batches} "
                        f"loss={batch_loss.item():.4f} avg={avg_val_loss_so_far:.4f} time={batch_time:.2f}s"
                    )
                    print(progress_msg)
                    append_runtime_log(log_dir, progress_msg)

                # ⚡ 强制刷新输出
                sys.stdout.flush()

                if MAX_BATCHES_PER_EPOCH > 0 and batch_idx >= MAX_BATCHES_PER_EPOCH:
                    stop_msg = f"[INFO] Early stop after {MAX_BATCHES_PER_EPOCH} validation batches for debugging"
                    print(stop_msg)
                    append_runtime_log(log_dir, stop_msg)
                    break

        val_loss = val_total_loss / val_num_batches
        val_metrics = {
            'total': val_loss,
            'sim': val_sim_loss / val_num_batches,
            'smooth': val_smooth_loss / val_num_batches,
            'diffeo': val_diffeo_loss / val_num_batches
        }

        # ========== Epoch 总结 ==========
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{EPOCHS} Summary:")
        print(f"  Train Loss: {avg_train_loss:.6f} (Sim: {avg_train_sim:.6f}, Smooth: {avg_train_smooth:.6f}, Diffeo: {avg_train_diffeo:.6f})")
        print(f"  Val Loss:   {val_loss:.6f} (Sim: {val_metrics['sim']:.6f}, Smooth: {val_metrics['smooth']:.6f}, Diffeo: {val_metrics['diffeo']:.6f})")

        # 保存日志
        save_training_log(log_dir, epoch+1, avg_train_loss, val_loss, train_metrics, val_metrics)

        # 学习率调度
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  Learning Rate: {current_lr:.2e}")

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_model_path = os.path.join(MODEL_DIR, "best_model.pt")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'val_loss': val_loss,
                'train_loss': avg_train_loss,
                'best_val_loss': best_val_loss,
                'best_epoch': best_epoch
            }, best_model_path)
            print(f"  [OK] 新的最佳模型已保存到: best_model.pt")

        # 每个epoch结束保存checkpoint（用于断点续训）
        checkpoint_save_path = os.path.join(MODEL_DIR, CHECKPOINT_NAME)
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'val_loss': val_loss,
            'train_loss': avg_train_loss,
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch
        }, checkpoint_save_path)

        # 定期保存带epoch编号的检查点（用于回溯）
        if (epoch + 1) % 10 == 0:
            checkpoint_epoch_path = os.path.join(MODEL_DIR, f"checkpoint_epoch_{epoch+1}.pt")
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'val_loss': val_loss,
                'train_loss': avg_train_loss,
                'best_val_loss': best_val_loss,
                'best_epoch': best_epoch
            }, checkpoint_epoch_path)
            print(f"  [OK] 检查点已保存: checkpoint_epoch_{epoch+1}.pt")

        print(f"{'='*80}\n")

    print(f"\n{'='*80}")
    print(f"[DONE] 训练完成")
    print(f"{'='*80}")
    print(f"  最佳模型: Epoch {best_epoch}")
    print(f"  最佳验证损失: {best_val_loss:.6f}")
    print(f"  模型保存路径: {os.path.join(MODEL_DIR, 'best_model.pt')}")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    train()
