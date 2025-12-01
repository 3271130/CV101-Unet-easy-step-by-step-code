import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import torch.nn as nn
import torch.optim as optim
from model import UNET
from utils import (
    load_checkpoint,
    save_checkpoint,
    get_loaders,
    check_accuracy,
    save_predictions_as_imgs,
)

# Hyperparameters
LEARNING_RATE = 1e-4
BATCH_SIZE = 16
NUM_EPOCHS = 3
IMAGE_HEIGHT = 160  # 1280 original
IMAGE_WIDTH = 240  # 1918 original
LOAD_MODEL = False  # 训练完一次后改成True计算精度
TRAIN_IMG_DIR = "data/train_images"
TRAIN_MASK_DIR = "data/train_masks"
VAL_IMG_DIR = "data/val_images"
VAL_MASK_DIR = "data/val_masks"


def get_device_config():
    """
    根据可用设备自动选择最佳配置
    优先级: CUDA > MPS > CPU
    """
    config = {}

    # 检测设备
    if torch.cuda.is_available():
        config['device'] = "cuda"
        config['device_type'] = "cuda"
        config['use_amp'] = True  # CUDA 支持混合精度训练
        config['num_workers'] = 4  # CUDA 可以使用多进程
        config['pin_memory'] = True  # CUDA 可以使用 pin_memory
        print("✅ 使用 CUDA 设备")
    elif torch.backends.mps.is_available():
        config['device'] = "mps"
        config['device_type'] = "mps"
        config['use_amp'] = False  # MPS 对混合精度支持有限
        config['num_workers'] = 0  # macOS/MPS 使用单进程
        config['pin_memory'] = False  # MPS 不需要 pin_memory
        print("✅ 使用 MPS 设备 (Apple Silicon)")
    else:
        config['device'] = "cpu"
        config['device_type'] = "cpu"
        config['use_amp'] = False  # CPU 不使用混合精度
        config['num_workers'] = 0  # CPU 使用单进程
        config['pin_memory'] = False  # CPU 不需要 pin_memory
        print("⚠️  使用 CPU 设备 (训练速度较慢)")

    return config


def train_fn(loader, model, optimizer, loss_fn, device, device_type, scaler=None):
    """
    训练函数
    Args:
        device: 设备名称 ("cuda", "mps", "cpu")
        device_type: 设备类型，用于 autocast ("cuda", "mps", "cpu")
        scaler: GradScaler (仅 CUDA 使用)
    """
    model.train()
    loop = tqdm(loader, desc="训练中")

    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device=device)
        targets = targets.float().unsqueeze(1).to(device=device)  # 添加通道维度

        # forward
        optimizer.zero_grad()  # 清空梯度

        if scaler is not None:
            # 使用混合精度训练 (CUDA)
            with torch.amp.autocast(device_type=device_type):
                predictions = model(data)
                loss = loss_fn(predictions, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # 不使用混合精度训练 (MPS/CPU)
            predictions = model(data)
            loss = loss_fn(predictions, targets)
            loss.backward()
            optimizer.step()

        # update tqdm loop
        loop.set_postfix(loss=loss.item())


def main():
    # 获取设备配置
    config = get_device_config()
    DEVICE = config['device']
    DEVICE_TYPE = config['device_type']
    USE_AMP = config['use_amp']
    NUM_WORKERS = config['num_workers']
    PIN_MEMORY = config['pin_memory']

    print(f"📊 训练配置:")
    print(f"   设备: {DEVICE}")
    print(f"   混合精度训练: {USE_AMP}")
    print(f"   数据加载进程数: {NUM_WORKERS}")
    print(f"   Pin Memory: {PIN_MEMORY}")
    print(f"   Batch Size: {BATCH_SIZE}")
    print("-" * 50)

    # 数据增强：包括旋转、平移、弹性变形和灰度值变化等，其中弹性变形尤为重要，因为它能帮助网络学习到变形不变性。
    train_transform = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Rotate(limit=35, p=0.5),  # 降低旋转概率，不是每个样本都旋转
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )
    val_transform = A.Compose(
        [
            A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
            A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255.0),
            ToTensorV2(),
        ]
    )

    model = UNET(in_channels=3, out_channels=1).to(DEVICE)  # 改变out_channels去迎合不同分类个数
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_loader, val_loader = get_loaders(
        TRAIN_IMG_DIR, TRAIN_MASK_DIR, VAL_IMG_DIR, VAL_MASK_DIR, BATCH_SIZE, train_transform, val_transform,
        NUM_WORKERS, PIN_MEMORY
    )

    # 根据设备类型选择是否使用混合精度训练
    if USE_AMP and DEVICE == "cuda":
        scaler = torch.cuda.amp.GradScaler()
        print("✅ 启用混合精度训练 (AMP)")
    else:
        scaler = None
        if DEVICE == "mps":
            print("ℹ️  MPS 设备不支持混合精度训练，使用全精度")
        else:
            print("ℹ️  CPU 设备不使用混合精度训练")

    for epoch in range(NUM_EPOCHS):
        print(f"\n📈 Epoch {epoch + 1}/{NUM_EPOCHS}")
        train_fn(train_loader, model, optimizer, loss_fn, DEVICE, DEVICE_TYPE, scaler)

        # save model
        checkpoint = {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        if scaler is not None:
            checkpoint["scaler"] = scaler.state_dict()
        save_checkpoint(checkpoint, filename=f"checkpoint_epoch_{epoch + 1}.pth.tar")

        # check accuracy
        check_accuracy(val_loader, model, device=DEVICE)

        # print some examples to a folder
        save_predictions_as_imgs(val_loader, model, folder="saved_images/", device=DEVICE)


if __name__ == "__main__":
    main()
