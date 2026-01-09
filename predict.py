"""
Prediction script for Swin Transformer.
Swin Transformer 预测脚本

Usage / 使用方法:
    python predict.py
    
Before running, modify img_path and model_weight_path.
运行前请修改 img_path 和 model_weight_path。
"""

import os
import json

import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

from model import swin_tiny_patch4_window7_224 as create_model


def predict(img_path: str, model_weight_path: str, class_json_path: str = './class_indices.json',
            num_classes: int = 5, device: str = None):
    """
    Predict the class of a single image.
    预测单张图片的类别
    
    Args:
        img_path: Path to input image / 输入图片路径
        model_weight_path: Path to model weights / 模型权重路径
        class_json_path: Path to class indices JSON / 类别索引JSON路径
        num_classes: Number of classes / 类别数量
        device: Device to use / 使用的设备
    
    Returns:
        Predicted class name and probability / 预测的类别名称和概率
    """
    # Device setup / 设备设置
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    # Data transform / 数据变换
    img_size = 224
    data_transform = transforms.Compose([
        # Convert to RGB if needed / 如果需要则转换为RGB
        transforms.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load image / 加载图片
    assert os.path.exists(img_path), f"Image not found: {img_path}"
    img = Image.open(img_path)
    original_img = img.copy()
    
    # Transform and add batch dimension / 变换并添加批次维度
    img = data_transform(img)
    img = torch.unsqueeze(img, dim=0)

    # Load class indices / 加载类别索引
    assert os.path.exists(class_json_path), f"Class indices file not found: {class_json_path}"
    with open(class_json_path, "r") as f:
        class_indict = json.load(f)

    # Create and load model / 创建并加载模型
    model = create_model(num_classes=num_classes).to(device)
    assert os.path.exists(model_weight_path), f"Model weights not found: {model_weight_path}"
    model.load_state_dict(torch.load(model_weight_path, map_location=device))
    model.eval()

    # Predict / 预测
    with torch.no_grad():
        output = torch.squeeze(model(img.to(device))).cpu()
        predict_probs = torch.softmax(output, dim=0)
        predict_class = torch.argmax(predict_probs).numpy()

    # Get results / 获取结果
    class_name = class_indict[str(predict_class)]
    probability = predict_probs[predict_class].numpy()

    return class_name, probability, predict_probs, class_indict, original_img


def main():
    """Main function for prediction demo / 预测演示主函数"""
    
    # Configuration / 配置
    # Modify these paths before running / 运行前请修改这些路径
    img_path = "./flower_photos/tulips1.png"
    model_weight_path = "./weights/model-7.pth"
    
    # Run prediction / 运行预测
    class_name, probability, predict_probs, class_indict, img = predict(
        img_path=img_path,
        model_weight_path=model_weight_path
    )

    # Display results / 显示结果
    print(f"\nPrediction Results / 预测结果:")
    print("-" * 40)
    for i in range(len(predict_probs)):
        print(f"Class / 类别: {class_indict[str(i)]:12s}  Prob / 概率: {predict_probs[i].numpy():.4f}")
    print("-" * 40)
    print(f"Predicted / 预测: {class_name}  Probability / 概率: {probability:.4f}")

    # Visualize / 可视化
    plt.figure(figsize=(8, 6))
    plt.imshow(img)
    plt.title(f"Predicted: {class_name} ({probability:.2%})")
    plt.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
