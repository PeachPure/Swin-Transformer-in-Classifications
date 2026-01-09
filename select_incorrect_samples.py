"""
Select and record incorrectly predicted samples.
筛选并记录预测错误的样本

This script identifies misclassified images and saves them to a record file.
此脚本识别分类错误的图像并保存到记录文件中。

Usage / 使用方法:
    python select_incorrect_samples.py --data-path ./flower_photos --weights ./weights/model-9.pth
"""

import os
import json
import argparse
import sys

import torch
from torchvision import transforms
from tqdm import tqdm

from my_dataset import MyDataSet
from model import swin_tiny_patch4_window7_224 as create_model
from utils import read_split_data


def main(args):
    # Device setup / 设备设置
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load validation data / 加载验证数据
    _, _, val_images_path, val_images_label = read_split_data(args.data_path)

    # Data transform / 数据变换
    img_size = 224
    data_transform = transforms.Compose([
        transforms.Resize(int(img_size * 1.143)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Create dataset and dataloader / 创建数据集和数据加载器
    val_dataset = MyDataSet(
        images_path=val_images_path,
        images_class=val_images_label,
        transform=data_transform
    )

    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    print(f"Using {nw} dataloader workers")

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=nw,
        collate_fn=val_dataset.collate_fn
    )

    # Create and load model / 创建并加载模型
    model = create_model(num_classes=args.num_classes).to(device)
    assert os.path.exists(args.weights), f"Weights not found: {args.weights}"
    model.load_state_dict(torch.load(args.weights, map_location=device))

    # Load class indices / 加载类别索引
    json_path = './class_indices.json'
    assert os.path.exists(json_path), f"Class indices not found: {json_path}"
    with open(json_path, "r") as f:
        class_indict = json.load(f)

    # Find incorrect predictions / 查找错误预测
    model.eval()
    incorrect_count = 0
    total_count = 0
    
    with torch.no_grad():
        with open(args.output, "w", encoding='utf-8') as f:
            f.write("# Incorrectly Predicted Samples / 预测错误的样本\n")
            f.write("# Format: file_path | True Label | Predicted Label\n")
            f.write("# 格式: 文件路径 | 真实标签 | 预测标签\n\n")
            
            data_loader = tqdm(val_loader, file=sys.stdout, desc="Analyzing")
            for step, (images, labels) in enumerate(data_loader):
                pred = model(images.to(device))
                pred_classes = torch.max(pred, dim=1)[1]
                
                # Compare predictions with labels / 比较预测与标签
                correct_mask = torch.eq(pred_classes, labels.to(device)).tolist()
                labels = labels.tolist()
                pred_classes = pred_classes.tolist()
                
                for i, is_correct in enumerate(correct_mask):
                    total_count += 1
                    if not is_correct:
                        incorrect_count += 1
                        file_name = val_images_path[batch_size * step + i]
                        true_label = class_indict[str(labels[i])]
                        pred_label = class_indict[str(pred_classes[i])]
                        f.write(f"{file_name} | True: {true_label} | Pred: {pred_label}\n")

    # Print summary / 打印摘要
    accuracy = (total_count - incorrect_count) / total_count * 100
    print(f"\nResults Summary / 结果摘要:")
    print(f"Total samples / 总样本数: {total_count}")
    print(f"Incorrect predictions / 错误预测数: {incorrect_count}")
    print(f"Accuracy / 准确率: {accuracy:.2f}%")
    print(f"Results saved to / 结果保存至: {args.output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Select Incorrect Samples / 筛选错误样本')
    parser.add_argument('--num_classes', type=int, default=5,
                        help='Number of classes / 类别数量')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size / 批次大小')
    parser.add_argument('--data-path', type=str, default='./flower_photos',
                        help='Path to dataset / 数据集路径')
    parser.add_argument('--weights', type=str, default='./weights/model-9.pth',
                        help='Path to model weights / 模型权重路径')
    parser.add_argument('--output', type=str, default='./incorrect_samples.txt',
                        help='Output file path / 输出文件路径')
    parser.add_argument('--device', default='cuda:0',
                        help='Device to use / 使用的设备')

    args = parser.parse_args()
    main(args)
