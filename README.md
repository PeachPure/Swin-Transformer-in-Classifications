# Swin Transformer for Image Classification

[中文版](#中文说明) | [English](#english)

---

## English

### Introduction

This project implements **Swin Transformer** for image classification tasks using PyTorch. Swin Transformer is a hierarchical Vision Transformer that uses shifted windows for efficient self-attention computation.

**Paper**: [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030)

### Features

- Complete Swin Transformer implementation (Tiny/Small/Base/Large variants)
- Transfer learning with ImageNet pretrained weights
- Training, validation, and prediction pipelines
- Confusion matrix visualization
- TensorBoard logging support
- Error analysis tools

### Project Structure

```
swin_transformer/
├── model.py                    # Swin Transformer model architecture
├── train.py                    # Training script
├── predict.py                  # Single image prediction
├── my_dataset.py               # Custom dataset class
├── utils.py                    # Utility functions (data split, training loop)
├── create_confusion_matrix.py  # Confusion matrix visualization
├── select_incorrect_samples.py # Error analysis tool
├── class_indices.json          # Class name mapping
├── weights/                    # Saved model weights
└── flower_photos/              # Dataset folder (example)
```

### Requirements

```bash
pip install torch torchvision tqdm matplotlib prettytable tensorboard pillow
```

### Quick Start

#### 1. Prepare Dataset

Download the flower classification dataset:
- [Google Storage](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz)
- [Baidu Cloud](https://pan.baidu.com/s/1QLCTA4sXnQAw_yvxPj9szg) (Code: 58p0)

Dataset structure:
```
flower_photos/
├── daisy/
├── dandelion/
├── roses/
├── sunflowers/
└── tulips/
```

#### 2. Download Pretrained Weights

| Model | Pretrained | Download |
|-------|------------|----------|
| Swin-Tiny | ImageNet-1K | [Link](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth) |
| Swin-Small | ImageNet-1K | [Link](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_small_patch4_window7_224.pth) |
| Swin-Base | ImageNet-1K | [Link](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224.pth) |
| Swin-Base | ImageNet-22K | [Link](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224_22k.pth) |

#### 3. Training

```bash
python train.py --data-path ./flower_photos --weights ./swin_tiny_patch4_window7_224.pth --epochs 10 --batch-size 8
```

**Arguments:**
- `--data-path`: Path to dataset folder
- `--weights`: Path to pretrained weights (empty string to train from scratch)
- `--num_classes`: Number of classes (default: 5)
- `--epochs`: Training epochs (default: 10)
- `--batch-size`: Batch size (default: 8)
- `--lr`: Learning rate (default: 0.0001)
- `--freeze-layers`: Freeze backbone layers (default: False)
- `--device`: Training device (default: cuda:0)

#### 4. Prediction

```bash
python predict.py
```

Modify `img_path` and `model_weight_path` in `predict.py` before running.

#### 5. Confusion Matrix

```bash
python create_confusion_matrix.py --data-path ./flower_photos --weights ./weights/model-9.pth
```

### Custom Dataset

1. Organize your data following the folder structure (one folder per class)
2. Update `--num_classes` in training and prediction scripts
3. The `class_indices.json` will be auto-generated during training

### Model Variants

```python
from model import (
    swin_tiny_patch4_window7_224,    # 28M params
    swin_small_patch4_window7_224,   # 50M params
    swin_base_patch4_window7_224,    # 88M params
    swin_base_patch4_window12_384,   # 88M params (384x384 input)
)
```

### Results

Training on flower dataset (5 classes) with Swin-Tiny:
- Validation Accuracy: ~95%+ after 10 epochs

### License

This project is for educational purposes. The Swin Transformer implementation is based on [Microsoft's official repository](https://github.com/microsoft/Swin-Transformer).

---

## 中文说明

### 简介

本项目使用 PyTorch 实现了 **Swin Transformer** 图像分类任务。Swin Transformer 是一种层次化的 Vision Transformer，通过移位窗口机制实现高效的自注意力计算。

**论文**: [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030)

### 特性

- 完整的 Swin Transformer 实现（Tiny/Small/Base/Large 变体）
- 支持 ImageNet 预训练权重迁移学习
- 训练、验证、预测完整流程
- 混淆矩阵可视化
- TensorBoard 日志记录
- 错误样本分析工具

### 项目结构

```
swin_transformer/
├── model.py                    # Swin Transformer 模型架构
├── train.py                    # 训练脚本
├── predict.py                  # 单张图片预测
├── my_dataset.py               # 自定义数据集类
├── utils.py                    # 工具函数（数据划分、训练循环）
├── create_confusion_matrix.py  # 混淆矩阵可视化
├── select_incorrect_samples.py # 错误样本分析
├── class_indices.json          # 类别名称映射
├── weights/                    # 模型权重保存目录
└── flower_photos/              # 数据集目录（示例）
```

### 环境依赖

```bash
pip install torch torchvision tqdm matplotlib prettytable tensorboard pillow
```

### 快速开始

#### 1. 准备数据集

下载花卉分类数据集：
- [Google Storage](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz)
- [百度网盘](https://pan.baidu.com/s/1QLCTA4sXnQAw_yvxPj9szg) 提取码: 58p0

数据集结构：
```
flower_photos/
├── daisy/        # 雏菊
├── dandelion/    # 蒲公英
├── roses/        # 玫瑰
├── sunflowers/   # 向日葵
└── tulips/       # 郁金香
```

#### 2. 下载预训练权重

| 模型 | 预训练数据 | 下载链接 |
|------|-----------|---------|
| Swin-Tiny | ImageNet-1K | [下载](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth) |
| Swin-Small | ImageNet-1K | [下载](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_small_patch4_window7_224.pth) |
| Swin-Base | ImageNet-1K | [下载](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224.pth) |
| Swin-Base | ImageNet-22K | [下载](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224_22k.pth) |

#### 3. 训练模型

```bash
python train.py --data-path ./flower_photos --weights ./swin_tiny_patch4_window7_224.pth --epochs 10 --batch-size 8
```

**参数说明：**
- `--data-path`: 数据集路径
- `--weights`: 预训练权重路径（设为空字符串则从头训练）
- `--num_classes`: 类别数量（默认: 5）
- `--epochs`: 训练轮数（默认: 10）
- `--batch-size`: 批次大小（默认: 8）
- `--lr`: 学习率（默认: 0.0001）
- `--freeze-layers`: 是否冻结主干网络（默认: False）
- `--device`: 训练设备（默认: cuda:0）

#### 4. 预测

```bash
python predict.py
```

运行前请修改 `predict.py` 中的 `img_path` 和 `model_weight_path`。

#### 5. 混淆矩阵

```bash
python create_confusion_matrix.py --data-path ./flower_photos --weights ./weights/model-9.pth
```

### 使用自定义数据集

1. 按照文件夹结构组织数据（每个类别一个文件夹）
2. 修改训练和预测脚本中的 `--num_classes` 参数
3. 训练时会自动生成 `class_indices.json` 文件

### 模型变体

```python
from model import (
    swin_tiny_patch4_window7_224,    # 28M 参数
    swin_small_patch4_window7_224,   # 50M 参数
    swin_base_patch4_window7_224,    # 88M 参数
    swin_base_patch4_window12_384,   # 88M 参数 (384x384 输入)
)
```

### 训练效果

在花卉数据集（5类）上使用 Swin-Tiny 训练：
- 验证集准确率：10 轮后可达 ~95%+

### 许可证

本项目仅供学习使用。Swin Transformer 实现基于 [微软官方仓库](https://github.com/microsoft/Swin-Transformer)。

---

## Acknowledgements / 致谢

- [Microsoft Swin-Transformer](https://github.com/microsoft/Swin-Transformer)
- [PyTorch](https://pytorch.org/)
