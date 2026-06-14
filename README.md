# AlexNet Tiny ImageNet 训练指南

## 文件说明

- **AlexNet.py**: AlexNet 模型实现
- **train.py**: 完整的训练脚本
- **inference.py**: 推理和预测脚本
- **data/tiny-imagenet-200/**: 数据集目录

## 快速开始

### 1. 安装依赖

```bash
pip install torch torchvision numpy
```

### 2. 启动训练

从项目根目录运行：

```bash
python train.py
```

**训练参数**：
- **Batch Size**: 128
- **Epochs**: 100
- **Learning Rate**: 0.001
- **Optimizer**: SGD with momentum (0.9)
- **Weight Decay**: 0.0005
- **学习率调度**: 每30个epoch降低为1/10

### 3. 训练过程

训练脚本会：
- 加载 Tiny ImageNet 数据集（200个类别）
- 使用数据增强（随机裁剪、水平翻转、颜色抖动）
- 每50个batch输出一次训练状态
- 每个epoch后进行验证
- 保存最佳模型到 `./checkpoints/best_model.pth`
- 每10个epoch保存一次检查点

**输出示例**：
```
Epoch [1/100]
  Batch [50/782], Loss: 5.2341, Acc: 2.34%
  Batch [100/782], Loss: 4.8932, Acc: 4.56%
Train Loss: 4.8234, Train Acc: 4.89%
Val Loss: 4.7123, Val Acc: 5.12%
✓ Best model saved: ./checkpoints/best_model.pth
```

### 4. 在测试集上进行推理

训练完成后，运行推理脚本：

```bash
python inference.py
```

该脚本会在5张测试图像上进行预测，并显示Top-3预测结果。

## 数据集结构

```
data/tiny-imagenet-200/
├── train/              # 训练集 (100,000张图像)
│   ├── n01443537/
│   ├── n01629819/
│   └── ...            # 200个类别文件夹
├── val/               # 验证集 (10,000张图像)
├── test/              # 测试集 (10,000张图像)
├── wnids.txt         # 类别ID列表
└── words.txt         # 类别名称描述
```

## 硬件要求

- **GPU推荐**: NVIDIA GPU with CUDA支持（训练速度快10-50倍）
- **内存**: 最少8GB (CUDA内存建议12GB+)
- **CPU模式**: 可以运行但会很慢，建议GPU

## 调优技巧

### 提高准确率

1. **增加训练轮数**: 修改 `train.py` 中的 `NUM_EPOCHS`
2. **调整学习率**: 修改 `LEARNING_RATE` (建议范围: 0.0001-0.01)
3. **使用预训练权重**: 修改 `train.py` 中的 `pretrained=True`
4. **增加数据增强**: 在 `train_transform` 中添加更多增强

### 加快训练速度

1. **增加批大小**: 修改 `BATCH_SIZE` (需要更多显存)
2. **增加工作进程**: 修改 `NUM_WORKERS` (取决于CPU核心数)
3. **使用梯度累积**: 在 `train.py` 中实现

## 常见问题

**Q: 显存不足？**
- 减小 `BATCH_SIZE` (如改为64或32)
- 减小输入分辨率 (改为192或160)

**Q: 训练很慢？**
- 检查是否使用GPU: `torch.cuda.is_available()` 应为True
- 增加 `NUM_WORKERS`

**Q: 模型不收敛？**
- 检查学习率是否太大
- 尝试减小学习率或使用预训练权重

## 输出文件

训练完成后会生成：
- `./checkpoints/best_model.pth`: 最佳模型权重
- `./checkpoints/checkpoint_epoch_10.pth`: 第10个epoch的检查点
- 等等...

## 恢复训练

如果训练中断，可以修改 `train.py` 来加载检查点继续训练。
