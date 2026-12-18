# PyTorch 手写数字识别

基于 PyTorch 构建的手写数字识别模型，使用 MNIST 数据集训练，支持识别单张图片中的 **0–9 手写数字**。
仓库包含训练代码、预测脚本及训练好的模型权重。可直接运行预测脚本，也可以重新训练生成权重。代码保留了学习过程中添加的详细中文注释和笔记，适合初学者学习参考。
## 文件说明
| 文件或目录 | 说明 |
| --- | --- |
| `mnist_best.pth` | 使用 MNIST 数据集训练得到的模型权重 |
| `train.py` | 定义模型、加载数据集、训练与测试、保存权重，并展示部分识别错误的图片 |
| `predict.py` | 加载已有权重，对自定义手写数字图片进行预处理和预测 |
| `prac.py` | 使用随机输入演示模型构建、损失计算、反向传播和参数更新 |
| `handwritten_test/` | 存放自己书写的数字测试图片 |

## 模型结构
```text
784 个输入 → 256 个隐藏神经元 → ReLu → 128 个隐藏神经元 → ReLU → 10 个类别分数
```
输入图片为 **28×28 灰度图**，输出类别对应数字 **0–9**。

## 使用方法
### 1. 安装依赖

```bash
pip install torch torchvision matplotlib pillow
```
当前代码使用 CUDA，需要安装支持本机显卡的 PyTorch。

### 2. 训练并测试模型
```bash
python train.py
```
首次运行会下载 MNIST 数据集。训练完成后保存模型权重，并输出测试准确率、展示部分错题图片。

### 3. 识别自己的手写数字
将图片放入 `handwritten_test\` 文件夹，然后运行：

```bash
python predict.py
```
预测脚本加载已有权重，不需要重新训练。

## 自定义图片要求

- 每张图片只包含一个数字。
- 使用白底黑字，数字完整、笔画清晰。
- 当前脚本支持的图片格式以代码中的扩展名列表为准。
脚本会进行黑白反转、裁剪、等比例缩放和居中处理。自定义图片与 MNIST 存在差异，实际识别效果可能低于 MNIST 测试集上的准确率。

12.18更新
先前的模型没有Linear(256,128)的隐藏层，导致模型对于数字特征识别的能力比较差，我让训练数据训练时增加随机的角度旋转、移动、压缩
让模型识别不同特征数字的能力更强，同时将60000张MNIST图片分成50000张训练集，10000张验证集，也就是添加了验证步骤，添加了早停机制
防止过拟合，规定patience = 3

## 预测结果（30次训练）
<img width="1856" height="989" alt="2384a9eb62b62ade3493042014fab475" src="https://github.com/user-attachments/assets/13fa6ecf-1985-4eeb-910b-2de642a74d45" />
<img width="1879" height="997" alt="9eb03afd7f8cbe1e332f65217d90beda" src="https://github.com/user-attachments/assets/1f34fb15-c9e0-4060-ab86-0af497bc17ea" />
<img width="1879" height="997" alt="85e3a4fc331dc05d189478ce824244dd" src="https://github.com/user-attachments/assets/9bebbbfc-871d-4e26-a65c-dba0f31b015f" />

