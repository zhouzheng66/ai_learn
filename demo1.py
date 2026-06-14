import torch 
import torch.nn as nn

x = torch.tensor([[1.0]])
t = torch.tensor([[0.0]])

# 网络模型

model = nn.Sequential(
    nn.Linear(1, 1,bias=False),
    nn.ReLU(),
    nn.Linear(1, 1,bias=False),
    nn.ReLU(),
    nn.Linear(1, 1,bias=False),
)
# 初始化权重
with torch.no_grad():
    model[0].weight.fill_(2.0)
    model[2].weight.fill_(3.0)
    model[4].weight.fill_(-1.0)

# 定义损失函数和优化器
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 训练100 轮
for epoch in range(1,100):
    loss = criterion(model(x), t)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch - 1)  % 10 == 0:
        print(f'Epoch {epoch}, | 预测值:{model(x).item():.4f}, 真实值:{t.item():.4f}, 损失:{loss.item():.4f}')