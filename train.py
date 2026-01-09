"""
Training script for Swin Transformer.
Swin Transformer 训练脚本

Usage / 使用方法:
    python train.py --data-path ./flower_photos --weights ./swin_tiny_patch4_window7_224.pth
"""

import os
import argparse

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

from my_dataset import MyDataSet
from model import swin_tiny_patch4_window7_224 as create_model
from utils import read_split_data, train_one_epoch, evaluate


def main(args):
    # Device setup / 设备设置
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create weights directory / 创建权重保存目录
    os.makedirs("./weights", exist_ok=True)

    # TensorBoard writer / TensorBoard记录器
    tb_writer = SummaryWriter()

    # Load and split data / 加载并划分数据
    train_images_path, train_images_label, val_images_path, val_images_label = read_split_data(args.data_path)

    # Data transforms / 数据变换
    # ImageNet normalization values / ImageNet归一化参数
    img_size = 224
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    data_transform = {
        "train": transforms.Compose([
            # Random crop and resize / 随机裁剪并调整大小
            transforms.RandomResizedCrop(img_size),
            # Random horizontal flip / 随机水平翻转
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ]),
        "val": transforms.Compose([
            # Resize slightly larger then center crop / 稍微放大后中心裁剪
            transforms.Resize(int(img_size * 1.143)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])
    }

    # Create datasets / 创建数据集
    train_dataset = MyDataSet(
        images_path=train_images_path,
        images_class=train_images_label,
        transform=data_transform["train"]
    )
    val_dataset = MyDataSet(
        images_path=val_images_path,
        images_class=val_images_label,
        transform=data_transform["val"]
    )

    # DataLoader setup / 数据加载器设置
    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    print(f"Using {nw} dataloader workers per process")

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=nw,
        collate_fn=train_dataset.collate_fn
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=nw,
        collate_fn=val_dataset.collate_fn
    )

    # Create model / 创建模型
    model = create_model(num_classes=args.num_classes).to(device)

    # Load pretrained weights / 加载预训练权重
    if args.weights:
        assert os.path.exists(args.weights), f"Weights file not found: {args.weights}"
        weights_dict = torch.load(args.weights, map_location=device)
        # Handle different weight formats / 处理不同的权重格式
        if "model" in weights_dict:
            weights_dict = weights_dict["model"]
        
        # Remove classification head weights / 删除分类头权重
        for k in list(weights_dict.keys()):
            if "head" in k:
                del weights_dict[k]
        
        msg = model.load_state_dict(weights_dict, strict=False)
        print(f"Loaded pretrained weights: {msg}")

    # Freeze layers if specified / 如果指定则冻结层
    if args.freeze_layers:
        for name, param in model.named_parameters():
            if "head" not in name:
                param.requires_grad_(False)
            else:
                print(f"Training: {name}")

    # Optimizer setup / 优化器设置
    pg = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(pg, lr=args.lr, weight_decay=5e-2)

    # Training loop / 训练循环
    best_acc = 0.0
    for epoch in range(args.epochs):
        # Train / 训练
        train_loss, train_acc = train_one_epoch(
            model=model,
            optimizer=optimizer,
            data_loader=train_loader,
            device=device,
            epoch=epoch
        )

        # Validate / 验证
        val_loss, val_acc = evaluate(
            model=model,
            data_loader=val_loader,
            device=device,
            epoch=epoch
        )

        # Log to TensorBoard / 记录到TensorBoard
        tb_writer.add_scalar("train_loss", train_loss, epoch)
        tb_writer.add_scalar("train_acc", train_acc, epoch)
        tb_writer.add_scalar("val_loss", val_loss, epoch)
        tb_writer.add_scalar("val_acc", val_acc, epoch)
        tb_writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch)

        # Save model / 保存模型
        torch.save(model.state_dict(), f"./weights/model-{epoch}.pth")
        
        # Save best model / 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "./weights/best_model.pth")
            print(f"Best model saved with accuracy: {best_acc:.4f}")

    print(f"Training completed. Best validation accuracy: {best_acc:.4f}")
    tb_writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Swin Transformer Training / Swin Transformer 训练')
    
    # Model parameters / 模型参数
    parser.add_argument('--num_classes', type=int, default=5,
                        help='Number of classes / 类别数量')
    
    # Training parameters / 训练参数
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs / 训练轮数')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size / 批次大小')
    parser.add_argument('--lr', type=float, default=0.0001,
                        help='Learning rate / 学习率')

    # Data parameters / 数据参数
    parser.add_argument('--data-path', type=str, default='./flower_photos',
                        help='Path to dataset / 数据集路径')

    # Pretrained weights / 预训练权重
    parser.add_argument('--weights', type=str, default='./swin_tiny_patch4_window7_224.pth',
                        help='Path to pretrained weights (empty string to train from scratch) / 预训练权重路径（空字符串则从头训练）')
    
    # Freeze layers / 冻结层
    parser.add_argument('--freeze-layers', type=bool, default=False,
                        help='Freeze backbone layers / 是否冻结主干网络')
    
    # Device / 设备
    parser.add_argument('--device', default='cuda:0',
                        help='Device to use (cuda:0 or cpu) / 使用的设备')

    args = parser.parse_args()
    main(args)
