PyTorch 手写数字识别
基于 PyTorch 构建的手写数字识别模型，使用 MNIST 数据集训练，支持识别 0–9 数字图片。仓库包含训练代码、预测脚本及训练好的模型权重。
附上python代码和大量注释，以及模型权重，适合用于学习参考，注释很详尽，全部是学习时添加的笔记
文件说明：
mnist_model.pth:基于MNIST手写数字图片数据集训练的模型的权重
data_demo.py:建立model，加载数据集并训练模型，导出权重
predict.py:读取我建立的handwritten_test文件夹，里面有我手写的0-9十个数字图片，喂给模型让他预测
train.py:用于初步理解模型的建立，如何求取loss，如何利用loss求取梯度，更新权重，进而预测数字
先安装依赖：
    pip install torch torchvision matplotlib pillow
训练并测试模型：
    python data_demo.py
使用已有权重预测：
    python predict.py
自定义图片应每张只包含一个数字。实际可读取的图片数量以预测脚本中的实现为准。
