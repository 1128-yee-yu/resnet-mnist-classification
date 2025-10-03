import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from model.resnet import ResNet
from data.dataloader import get_data_loaders
from utils.train import train

# 数据预处理和加载
train_loader, test_loader = get_data_loaders()

# 训练配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ResNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
# 学习率调度器已在train函数内部定义，无需在此传递
# 执行训练
final_acc = train(model, train_loader, test_loader, criterion, optimizer, epochs=15, device=device)
print(f"Best Accuracy: {final_acc:.2f}%")