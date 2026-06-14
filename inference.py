import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from pathlib import Path
import json
from AlexNet import alexnet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_class_names():
    """加载类别名称"""
    words_file = Path("./data/tiny-imagenet-200/words.txt")
    wnids_file = Path("./data/tiny-imagenet-200/wnids.txt")
    
    # 读取wnids (class indices)
    with open(wnids_file, 'r') as f:
        wnids = [line.strip() for line in f.readlines()]
    
    # 读取words (class descriptions)
    words_dict = {}
    with open(words_file, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split('\t', 1)
            if len(parts) == 2:
                words_dict[parts[0]] = parts[1]
    
    # 创建索引到类名的映射
    class_names = [words_dict.get(wnid, wnid) for wnid in wnids]
    return class_names


def predict_image(model, image_path, top_k=5):
    """对单张图像进行预测"""
    # 预处理
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])
    
    # 加载图像
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    # 预测
    model.eval()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
    
    # 获取top k预测
    top_probs, top_indices = torch.topk(probabilities, top_k)
    
    return top_probs[0].cpu(), top_indices[0].cpu()


def main():
    # 加载类别名称
    print("Loading class names...")
    class_names = load_class_names()
    num_classes = len(class_names)
    
    # 初始化模型
    print(f"Loading model (num_classes={num_classes})...")
    model = alexnet(num_classes=num_classes, pretrained=False)
    
    # 加载权重
    checkpoint_path = Path("./checkpoints/best_model.pth")
    if checkpoint_path.exists():
        state_dict = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
        print(f"✓ Loaded weights from {checkpoint_path}")
    else:
        print(f"⚠ Checkpoint not found at {checkpoint_path}")
        print("  Please train the model first using: python train.py")
        return
    
    model = model.to(DEVICE)
    
    # 测试图像路径
    test_image = Path("./data/tiny-imagenet-200/test/images")
    image_files = list(test_image.glob("*.JPEG"))
    
    if not image_files:
        print("⚠ No test images found")
        return
    
    # 预测
    print(f"\nTesting on {len(image_files[:5])} sample images...\n")
    for image_path in image_files[:5]:
        print(f"Image: {image_path.name}")
        top_probs, top_indices = predict_image(model, image_path, top_k=3)
        
        for rank, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
            class_name = class_names[idx.item()]
            print(f"  {rank}. {class_name}: {prob.item():.4f}")
        print()


if __name__ == "__main__":
    main()
