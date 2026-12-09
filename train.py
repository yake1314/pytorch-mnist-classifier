import torch
from torch import nn

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784,128),
    nn.ReLU(),
    nn.Linear(128,10)
)

x = torch.rand(1,1,28,28)

scores = model(x)
probablities= torch.softmax(scores,dim=1)

print("各类别概率:",probablities.detach())
print("预测数字",probablities.argmax(dim=1).item())

y = torch.tensor([3])

criterion = nn.CrossEntropyLoss()
loss = criterion(scores,y)
print("损失：",loss.item())


optimizer=torch.optim.SGD(model.parameters(),lr=0.1)

optimizer.zero_grad()#清空旧的梯度
loss.backward()#计算本次的梯度
optimizer.step()#更新权重

new_scores = model(x)
new_loss = criterion(new_scores,y)

print("更新前的损失",loss.item())


p_new = torch.softmax(new_scores,dim=1)
print("更新后的预测值",p_new.argmax(dim=1).item())
print("更新后的损失",new_loss.item())
