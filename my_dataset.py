"""
Custom Dataset for image classification.
图像分类自定义数据集

This module provides a custom PyTorch Dataset class for loading images.
本模块提供用于加载图像的自定义PyTorch数据集类。
"""

from PIL import Image
import torch
from torch.utils.data import Dataset
from typing import List, Optional, Callable, Tuple


class MyDataSet(Dataset):
    """
    Custom Dataset for image classification.
    图像分类自定义数据集
    
    Args:
        images_path: List of image file paths / 图像文件路径列表
        images_class: List of class labels / 类别标签列表
        transform: Optional transform to apply / 可选的数据变换
    """

    def __init__(self, images_path: List[str], images_class: List[int], 
                 transform: Optional[Callable] = None):
        self.images_path = images_path
        self.images_class = images_class
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of samples / 返回样本数量"""
        return len(self.images_path)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample by index.
        根据索引获取样本
        
        Args:
            index: Sample index / 样本索引
            
        Returns:
            Tuple of (image, label) / (图像, 标签) 元组
        """
        img = Image.open(self.images_path[index])
        
        # Ensure RGB mode / 确保RGB模式
        # RGB: color image, L: grayscale image
        # RGB: 彩色图片, L: 灰度图片
        if img.mode != 'RGB':
            raise ValueError(f"Image is not RGB mode: {self.images_path[index]}")
        
        label = self.images_class[index]

        if self.transform is not None:
            img = self.transform(img)

        return img, label

    @staticmethod
    def collate_fn(batch: List[Tuple[torch.Tensor, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Custom collate function for DataLoader.
        DataLoader的自定义整理函数
        
        Args:
            batch: List of (image, label) tuples / (图像, 标签) 元组列表
            
        Returns:
            Batched images and labels / 批量图像和标签
        """
        # Reference / 参考:
        # https://github.com/pytorch/pytorch/blob/main/torch/utils/data/_utils/collate.py
        images, labels = tuple(zip(*batch))
        images = torch.stack(images, dim=0)
        labels = torch.as_tensor(labels)
        return images, labels
