"""
Utility functions for Swin Transformer training.
Swin Transformer 训练工具函数

This module provides utility functions for:
本模块提供以下工具函数：
- Data splitting / 数据划分
- Training loop / 训练循环
- Evaluation / 评估
- Visualization / 可视化
"""

import os
import sys
import json
import pickle
import random
from typing import List, Tuple

import torch
from tqdm import tqdm
import matplotlib.pyplot as plt


def read_split_data(root: str, val_rate: float = 0.2) -> Tuple[List[str], List[int], List[str], List[int]]:
    """
    Read and split dataset into training and validation sets.
    读取并划分数据集为训练集和验证集
    
    Args:
        root: Path to dataset root directory / 数据集根目录路径
        val_rate: Validation set ratio (default: 0.2) / 验证集比例（默认: 0.2）
    
    Returns:
        Tuple of (train_paths, train_labels, val_paths, val_labels)
        返回 (训练集路径, 训练集标签, 验证集路径, 验证集标签) 元组
    """
    random.seed(0)  # Ensure reproducibility / 确保可复现性
    assert os.path.exists(root), f"Dataset root not found: {root}"

    # Get class folders / 获取类别文件夹
    class_names = [cla for cla in os.listdir(root) if os.path.isdir(os.path.join(root, cla))]
    class_names.sort()  # Sort for consistency across platforms / 排序以确保跨平台一致性
    
    # Create class indices mapping / 创建类别索引映射
    class_indices = {name: idx for idx, name in enumerate(class_names)}
    
    # Save class indices to JSON / 保存类别索引到JSON
    json_str = json.dumps({v: k for k, v in class_indices.items()}, indent=4)
    with open('class_indices.json', 'w') as f:
        f.write(json_str)

    # Initialize lists / 初始化列表
    train_images_path = []
    train_images_label = []
    val_images_path = []
    val_images_label = []
    every_class_num = []
    
    # Supported image formats / 支持的图像格式
    supported_formats = [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]

    # Process each class / 处理每个类别
    for class_name in class_names:
        class_path = os.path.join(root, class_name)
        
        # Get all supported images / 获取所有支持的图像
        images = [
            os.path.join(root, class_name, img) 
            for img in os.listdir(class_path)
            if os.path.splitext(img)[-1] in supported_formats
        ]
        images.sort()  # Sort for consistency / 排序以确保一致性
        
        class_idx = class_indices[class_name]
        every_class_num.append(len(images))
        
        # Random split / 随机划分
        val_images = random.sample(images, k=int(len(images) * val_rate))

        for img_path in images:
            if img_path in val_images:
                val_images_path.append(img_path)
                val_images_label.append(class_idx)
            else:
                train_images_path.append(img_path)
                train_images_label.append(class_idx)

    # Print statistics / 打印统计信息
    print(f"Found {sum(every_class_num)} images in dataset")
    print(f"Training images: {len(train_images_path)}")
    print(f"Validation images: {len(val_images_path)}")
    
    assert len(train_images_path) > 0, "No training images found"
    assert len(val_images_path) > 0, "No validation images found"

    return train_images_path, train_images_label, val_images_path, val_images_label


def plot_data_loader_image(data_loader, class_json_path: str = './class_indices.json'):
    """
    Visualize images from DataLoader.
    可视化DataLoader中的图像
    
    Args:
        data_loader: PyTorch DataLoader / PyTorch数据加载器
        class_json_path: Path to class indices JSON / 类别索引JSON路径
    """
    batch_size = data_loader.batch_size
    plot_num = min(batch_size, 4)

    assert os.path.exists(class_json_path), f"Class indices file not found: {class_json_path}"
    with open(class_json_path, 'r') as f:
        class_indices = json.load(f)

    for images, labels in data_loader:
        fig, axes = plt.subplots(1, plot_num, figsize=(12, 4))
        for i in range(plot_num):
            # [C, H, W] -> [H, W, C]
            img = images[i].numpy().transpose(1, 2, 0)
            # Reverse normalization / 反归一化
            img = (img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255
            img = img.astype('uint8')
            
            label = labels[i].item()
            ax = axes[i] if plot_num > 1 else axes
            ax.imshow(img)
            ax.set_xlabel(class_indices[str(label)])
            ax.set_xticks([])
            ax.set_yticks([])
        plt.tight_layout()
        plt.show()
        break  # Only show first batch / 只显示第一个批次


def write_pickle(data: list, file_path: str):
    """
    Save data to pickle file.
    保存数据到pickle文件
    """
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)


def read_pickle(file_path: str) -> list:
    """
    Load data from pickle file.
    从pickle文件加载数据
    """
    with open(file_path, 'rb') as f:
        return pickle.load(f)



def train_one_epoch(model, optimizer, data_loader, device, epoch: int) -> Tuple[float, float]:
    """
    Train model for one epoch.
    训练模型一个epoch
    
    Args:
        model: PyTorch model / PyTorch模型
        optimizer: Optimizer / 优化器
        data_loader: Training DataLoader / 训练数据加载器
        device: Device to use / 使用的设备
        epoch: Current epoch number / 当前epoch编号
    
    Returns:
        Tuple of (average_loss, accuracy) / (平均损失, 准确率) 元组
    """
    model.train()
    loss_function = torch.nn.CrossEntropyLoss()
    
    accu_loss = torch.zeros(1).to(device)  # Accumulated loss / 累计损失
    accu_num = torch.zeros(1).to(device)   # Accumulated correct predictions / 累计正确预测数
    optimizer.zero_grad()

    sample_num = 0
    data_loader = tqdm(data_loader, file=sys.stdout, desc=f"[Train Epoch {epoch}]")
    
    for step, (images, labels) in enumerate(data_loader):
        sample_num += images.shape[0]

        # Forward pass / 前向传播
        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]
        accu_num += torch.eq(pred_classes, labels.to(device)).sum()

        # Compute loss / 计算损失
        loss = loss_function(pred, labels.to(device))
        
        # Backward pass / 反向传播
        loss.backward()
        accu_loss += loss.detach()

        # Update progress bar / 更新进度条
        data_loader.set_postfix({
            'loss': f'{accu_loss.item() / (step + 1):.3f}',
            'acc': f'{accu_num.item() / sample_num:.3f}'
        })

        # Check for NaN loss / 检查NaN损失
        if not torch.isfinite(loss):
            print(f'WARNING: Non-finite loss ({loss}), ending training')
            sys.exit(1)

        # Update weights / 更新权重
        optimizer.step()
        optimizer.zero_grad()

    return accu_loss.item() / (step + 1), accu_num.item() / sample_num


@torch.no_grad()
def evaluate(model, data_loader, device, epoch: int) -> Tuple[float, float]:
    """
    Evaluate model on validation set.
    在验证集上评估模型
    
    Args:
        model: PyTorch model / PyTorch模型
        data_loader: Validation DataLoader / 验证数据加载器
        device: Device to use / 使用的设备
        epoch: Current epoch number / 当前epoch编号
    
    Returns:
        Tuple of (average_loss, accuracy) / (平均损失, 准确率) 元组
    """
    model.eval()
    loss_function = torch.nn.CrossEntropyLoss()

    accu_num = torch.zeros(1).to(device)   # Accumulated correct predictions / 累计正确预测数
    accu_loss = torch.zeros(1).to(device)  # Accumulated loss / 累计损失

    sample_num = 0
    data_loader = tqdm(data_loader, file=sys.stdout, desc=f"[Valid Epoch {epoch}]")
    
    for step, (images, labels) in enumerate(data_loader):
        sample_num += images.shape[0]

        # Forward pass / 前向传播
        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]
        accu_num += torch.eq(pred_classes, labels.to(device)).sum()

        # Compute loss / 计算损失
        loss = loss_function(pred, labels.to(device))
        accu_loss += loss

        # Update progress bar / 更新进度条
        data_loader.set_postfix({
            'loss': f'{accu_loss.item() / (step + 1):.3f}',
            'acc': f'{accu_num.item() / sample_num:.3f}'
        })

    return accu_loss.item() / (step + 1), accu_num.item() / sample_num
