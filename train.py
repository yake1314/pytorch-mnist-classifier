import torch
from torch import nn

#建立model(只有一层隐藏层)
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784,128),
    nn.ReLU(),
    nn.Linear(128,10)
)
#随机一个张量当作图片
x = torch.rand(1,1,28,28)

#1、丢给模型计算 2、将结果归一化，作为概率值
scores = model(x)
probablities= torch.softmax(scores,dim=1)

print("各类别概率:",probablities.detach())
print("预测数字",probablities.argmax(dim=1).item())

#给出标签：这张图片的真实数字
y = torch.tensor([3])
#损失函数，计算损失
criterion = nn.CrossEntropyLoss()
loss = criterion(scores,y)
print("损失：",loss.item())

#建立优化器，利用SGD(梯度下降方法),学习率为0.1
optimizer=torch.optim.SGD(model.parameters(),lr=0.1)

optimizer.zero_grad()#清空旧的梯度
loss.backward()#计算本次的梯度
optimizer.step()#更新权重

#重新算结果
new_scores = model(x)
new_loss = criterion(new_scores,y)

print("更新前的损失",loss.item())

p_new = torch.softmax(new_scores,dim=1)
print("更新后的预测值",p_new.argmax(dim=1).item())
print("更新后的损失",new_loss.item())

