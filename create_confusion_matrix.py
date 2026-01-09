"""
Confusion Matrix visualization for model evaluation.
混淆矩阵可视化，用于模型评估

Usage / 使用方法:
    python create_confusion_matrix.py --data-path ./flower_photos --weights ./weights/model-9.pth
"""

import os
import json
import argparse
import sys
from typing import List

import torch
from torchvision import transforms
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from prettytable import PrettyTable

from utils import read_split_data
from my_dataset import MyDataSet
from model import swin_tiny_patch4_window7_224 as create_model


class ConfusionMatrix:
    """
    Confusion Matrix for multi-class classification.
    多分类混淆矩阵
    
    Args:
        num_classes: Number of classes / 类别数量
        labels: List of class names / 类别名称列表
    """
    def __init__(self, num_classes: int, labels: List[str]):
        self.matrix = np.zeros((num_classes, num_classes))
        self.num_classes = num_classes
        self.labels = labels

    def update(self, preds: np.ndarray, labels: np.ndarray):
        """
        Update confusion matrix with predictions.
        用预测结果更新混淆矩阵
        """
        for p, t in zip(preds, labels):
            self.matrix[p, t] += 1

    def summary(self):
        """
        Print classification metrics summary.
        打印分类指标摘要
        """
        # Calculate overall accuracy / 计算总体准确率
        sum_TP = sum(self.matrix[i, i] for i in range(self.num_classes))
        acc = sum_TP / np.sum(self.matrix)
        print(f"\nOverall Accuracy / 总体准确率: {acc:.4f}")

        # Per-class metrics / 每类指标
        table = PrettyTable()
        table.field_names = ["Class / 类别", "Precision / 精确率", "Recall / 召回率", "Specificity / 特异性"]
        
        for i in range(self.num_classes):
            TP = self.matrix[i, i]
            FP = np.sum(self.matrix[i, :]) - TP
            FN = np.sum(self.matrix[:, i]) - TP
            TN = np.sum(self.matrix) - TP - FP - FN
            
            Precision = round(TP / (TP + FP), 3) if TP + FP != 0 else 0.
            Recall = round(TP / (TP + FN), 3) if TP + FN != 0 else 0.
            Specificity = round(TN / (TN + FP), 3) if TN + FP != 0 else 0.
            
            table.add_row([self.labels[i], Precision, Recall, Specificity])
        
        print(table)

    def plot(self, save_path: str = None):
        """
        Plot confusion matrix heatmap.
        绘制混淆矩阵热力图
        
        Args:
            save_path: Optional path to save figure / 可选的图片保存路径
        """
        matrix = self.matrix
        print(f"\nConfusion Matrix / 混淆矩阵:\n{matrix}")
        
        plt.figure(figsize=(10, 8))
        plt.imshow(matrix, cmap=plt.cm.Blues)

        # Set axis labels / 设置坐标轴标签
        plt.xticks(range(self.num_classes), self.labels, rotation=45, ha='right')
        plt.yticks(range(self.num_classes), self.labels)
        plt.colorbar()
        plt.xlabel('True Labels / 真实标签')
        plt.ylabel('Predicted Labels / 预测标签')
        plt.title('Confusion Matrix / 混淆矩阵')

        # Add text annotations / 添加文本标注
        thresh = matrix.max() / 2
        for x in range(self.num_classes):
            for y in range(self.num_classes):
                value = int(matrix[y, x])
                plt.text(x, y, value,
                         verticalalignment='center',
                         horizontalalignment='center',
                         color="white" if value > thresh else "black")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved confusion matrix to: {save_path}")
        
        plt.show()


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

    nw = min([os.cpu_count(), args.batch_size if args.batch_size > 1 else 0, 8])
    print(f"Using {nw} dataloader workers")

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=nw,
        collate_fn=val_dataset.collate_fn
    )

    # Create and load model / 创建并加载模型
    model = create_model(num_classes=args.num_classes)
    assert os.path.exists(args.weights), f"Weights not found: {args.weights}"
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device)

    # Load class indices / 加载类别索引
    json_path = './class_indices.json'
    assert os.path.exists(json_path), f"Class indices not found: {json_path}"
    with open(json_path, 'r') as f:
        class_indict = json.load(f)

    labels = [label for _, label in class_indict.items()]
    confusion = ConfusionMatrix(num_classes=args.num_classes, labels=labels)

    # Evaluate / 评估
    model.eval()
    with torch.no_grad():
        for val_images, val_labels in tqdm(val_loader, file=sys.stdout, desc="Evaluating"):
            outputs = model(val_images.to(device))
            outputs = torch.softmax(outputs, dim=1)
            outputs = torch.argmax(outputs, dim=1)
            confusion.update(outputs.cpu().numpy(), val_labels.cpu().numpy())

    # Show results / 显示结果
    confusion.plot()
    confusion.summary()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Confusion Matrix Visualization / 混淆矩阵可视化')
    parser.add_argument('--num_classes', type=int, default=5,
                        help='Number of classes / 类别数量')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size / 批次大小')
    parser.add_argument('--data-path', type=str, default='./flower_photos',
                        help='Path to dataset / 数据集路径')
    parser.add_argument('--weights', type=str, default='./weights/model-9.pth',
                        help='Path to model weights / 模型权重路径')
    parser.add_argument('--device', default='cuda:0',
                        help='Device to use / 使用的设备')

    args = parser.parse_args()
    main(args)
