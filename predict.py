import torch
from torch import nn
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from PIL import ImageOps
from torchvision import transforms
from PIL import ImageFilter

#找到当前代码文件的父文件夹
folder = Path(__file__).resolve().parent

device = torch.device("cuda")

#初始化模型
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784,256),
    nn.ReLU(),
    nn.Linear(256,128),
    nn.ReLU(),
    nn.Linear(128,10)
)
#读取之前训练的权重
weights = torch.load(
    folder / "mnist_best.pth",
    map_location="cpu",
    #读取出来的权重先放cpu
    weights_only=True
)

model.load_state_dict(weights)
model = model.to(device)
#模型装载权重，一并搬到GPU
model.eval()
#模型切换为评估模式

print("权重加载成功，模型设备位于",next(model.parameters()).device)
print("测试图片目录:",folder/"handwritten_test/宋体")

image_folder = folder/"handwritten_test/Jokerman"
image_paths = sorted(
    p for p in image_folder.iterdir()
    #iterdir->遍历文件夹中的文件和目录
    if p.suffix.lower() in {".png",".jpg",".webp"}
    #取扩展名转小写
)
if not image_paths:
    raise ValueError("没有图片")

#给每张图片准备对应的模型输入和展示图片
input_images = []
processed_images =[]

#一个个处理手写图片
for image_path in image_paths:
    #把打开的图像对象命名为 source
    with Image.open(image_path) as source:
        image = source.convert("L")#转灰度
    digit = ImageOps.invert(image)
    #黑白反转
    #这里lambda是创建一个小函数，如果p>50返回255，否则返回0
    mask = digit.point(lambda p: 255 if p > 120 else 0)
    box = mask.getbbox()

    if box is None:
        raise ValueError(f"{image_path.name}：没有找到数字")

    # 裁剪并保持比例缩小
    digit = mask.crop(box)
    digit.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # 缩小后重新拉开明暗差距，让笔画更亮
    digit = ImageOps.autocontrast(digit)
    canvas = Image.new("L",(28,28),0)#创建画布
    left = (28-digit.width)//2
    top = (28-digit.height)//2
    canvas.paste(digit,(left,top))
    #把数字安排到画布正中间

    input_images.append(transforms.ToTensor()(canvas))
    processed_images.append(canvas)
x = torch.stack(input_images).to(device)#多张图片叠到一批，直接打包给模型

#预测这一批图片
with torch.no_grad():
    score = model(x)
    predictions = score.argmax(dim=1).cpu().tolist()
    #在GPU运算完后搬回CPU，然后转回普通python列表（结果有10个元素）

#输出预测的结果
for image_path,prediction in zip(image_paths,predictions):
    print(f"{image_path.name}->预测:{prediction}")


#画图部分
columns = min(5,len(image_paths))
rows = (len(image_paths)+columns-1)//columns#一行最多5张，多了换行

#fig:画布 axes 每个小图区域组成的二维数组
fig,axes = plt.subplots(
    rows,columns,#创建几行几列的区域
    figsize=(columns*2.5,rows*3),#尺寸
    #保持二维结构
    squeeze = False
)

for i, ax in enumerate(axes.flat):
    if i < len(image_paths):
        ax.imshow(processed_images[i], cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"{image_paths[i].name}\nPrediction: {predictions[i]}"
        )
    ax.axis("off")

plt.tight_layout()
plt.show()
