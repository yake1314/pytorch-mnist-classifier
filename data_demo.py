import torch
from torchvision import datasets,transforms
from torch.utils.data import DataLoader
from torch import nn
import matplotlib.pyplot as plt
from pathlib import Path





dataset = datasets.MNIST(
    root="./data",
    train = True,
    download=True,
    transform=transforms.Compose([
        transforms.RandomAffine(
            degrees=0,                 # 不旋转
            translate=(0.08, 0.08),    # 横竖各随机移动约 0～2 个像素
            fill=0,                    # 移动后露出的空白填成黑色
        ),
        transforms.ToTensor(),
    ]),
)#这里是获取MNIST数据集里的手写数字图片用于训练

#image,label = dataset[0]取数据集的第一张图片

device = torch.device("cuda")
print("使用：",torch.cuda.get_device_name(0))

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784,128),
    nn.ReLU(),
    nn.Linear(128,10)
)

#这里是我们建立的多层模型，sequential表示结果按顺序一层一层计算
#首先是将图片的数据展开
#然后进入Linear，784个权重，要输出128个结果，表示有784*128个权重
#RELU就是只取正数
#Linear就是128个输入（上一层的128个输出），输出10个结果，这一层1280个权重


#score = model(x)#把图片放到我们建立的模型中

#print("真实数字",label)
#print("预测数字",score.argmax(dim=1).item())
#.argmax就是取模型输出的10个结果的最大值的索引，.item()则是代表的数字
model = model.to(device)#加载到GPU
print("模型所在设备：", next(model.parameters()).device)
#y = torch.tensor([label])#设定一个张量，就是训练图的标签
criterion = nn.CrossEntropyLoss()#loss计算器
#这个方法接收原始分数，内部计算对应负概率对数
optimizer = torch.optim.SGD(model.parameters(),lr=0.1)

#loss = criterion(score,y)
#这里是建立优化器，然后利用SGD梯度下降方法，学习率是0.1,
#算出loss

#optimizer.zero_grad()
#清空上一次留下的梯度
#loss.backward()
#重新算出每个权重的梯度
#optimizer.step()
#优化器和梯度更新权重，减小loss


loader = DataLoader(
    dataset,
    batch_size=64,#一批最多64张
    shuffle=True
)
#批量训练,进行6轮
for epoch in range(6):
    for images,labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        #先把要训练的图片和标签搭载到GPU

        scores = model(images)
        loss = criterion(scores,labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"第{epoch+1}轮，最后一批损失：{loss.item():.4f}")

#保存并导出权重
model_path = Path(__file__).parent / "mnist_model.pth"
torch.save(model.state_dict(),model_path)
print("权重已保存到",model_path)

#测试-建立测试数据集
test_dataset = datasets.MNIST(
    root = "./data",
    train= False,
    download = True,
    transform = transforms.ToTensor()
)
test_loader = DataLoader(test_dataset,batch_size=64)
#.eval()->模型进入评估模式
model.eval()
correct = 0
total = 0

#开始评估
with torch.no_grad():
    for images,labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        #同样，提取出来的图片和标签先弄到GPU
        scores = model(images)
        predictions = scores.argmax(dim=1)
        correct += (predictions==labels).sum().item()
        #比较pre和labels 相同为true(1),正确数加一，用.sum()累加，item将这个单元素张量转换为数字

        total += labels.size(0)

print(f"准确率:{correct/total:.2%}")

#展示6张判断错误的图片
wrong_images =[]
wrong_labels=[]
wrong_predictions=[]

with torch.no_grad():
    for images,labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        predictions=model(images).argmax(dim=1)
        for image,label,prediction in zip(images,labels,predictions):
            #从一批图片和标签里面一次取出一张，zip代表对应取
            if prediction.item() != label.item():
                #这张图片认错了
                wrong_images.append(image.cpu())
                wrong_labels.append(label.item())
                #加到列表里
                wrong_predictions.append(prediction.item())

            if len(wrong_images)==6:#就收集六张
                break
        if len(wrong_images) ==6:
            break;

# 分别统计0～9的识别情况
class_correct = [0] * 10
class_total = [0] * 10

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        predictions = model(images).argmax(dim=1)

        for digit in range(10):
            mask = labels == digit  # 找到这批中真实标签为digit的图片

            class_total[digit] += mask.sum().item()
            class_correct[digit] += (
                (predictions == labels) & mask
            ).sum().item()

for digit in range(10):
    accuracy = class_correct[digit] / class_total[digit]
    print(f"数字{digit}：准确率 {accuracy:.2%}")



#以下是matplotlib的代码，先创建画布
fig,axes = plt.subplots(1,len(wrong_images),figsize=(12,3))

for i ,ax in enumerate(axes):
    ax.imshow(wrong_images[i].squeeze(0),cmap="gray")
    ax.set_title(
        f"True:{wrong_labels[i]}\nPred:{wrong_predictions[i]}"
    )
    ax.axis("off")
plt.tight_layout()
plt.show()
