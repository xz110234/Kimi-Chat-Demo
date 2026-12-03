import torch
from torch import nn#Neural Network的缩写
from torch.utils.data import DataLoader#数据加载器把数据打包成一个批次
from torchvision import datasets#torchvision处理视觉任务的库
from torchvision.transforms import ToTensor#ToTensor把图片转为张量（special data）格式

# 1. 准备数据 (会自动下载大约30MB的FashionMNIST数据集到当前目录的data文件夹)
print("正在下载/加载数据...")
training_data = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=ToTensor()
)
test_data = datasets.FashionMNIST(
    root="data", train=False, download=True, transform=ToTensor()
)

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)#batch_size=64,一个批次喂64张图;huffle=True打乱顺序；train_dataloader?too much data仅有CPU无法支持
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=False)
print("数据加载完成！")

# 2. 定义神经网络模型 (全连接网络)
class NeuralNetwork(nn.Module):#pytorch中自定义模型必须继承nn.Module这个父类
    def __init__(self):
        super().__init__()#固定写法，初始化nn.Module
        self.flatten = nn.Flatten()#多维转一维
        self.linear_relu_stack = nn.Sequential(#nn.Sequential一个容器，里面的层按顺序执行
            nn.Linear(28*28, 512),#压缩/变换数据784个特征输出512个特征
            nn.ReLU(),#激活函数if输出为负数变为0，正数保留学习复杂规律的关键
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):#forward是定义前向传播的规则 执行model(x)pytorch自动运行
        x = self.flatten(x)#x是输入的图片张量
        logits = self.linear_relu_stack(x)
        return logits#10个类别的得分

model = NeuralNetwork()#实例化这个类，形成真正的模型对象#实例化按图纸造成实物

# 3. 定义损失函数和优化器
loss_fn = nn.CrossEntropyLoss()#预测与实际的差
optimizer = torch.optim.SGD(model.parameters(), lr=0.001)#optimizer反馈loss调整参数；SGD调整参数的一种方法；model.parameters()告诉optimizer调整哪些参数（权重与偏置）；lr学习率即调整参数的步子

# 4. 定义训练函数
def train(dataloader, model, loss_fn, optimizer):
    model.train()#规范开始
    for batch, (X, y) in enumerate(dataloader):#x照片y对应真实标签
        # 前向传播
        pred = model(X)#自动调动forward 得到预测分数
        loss = loss_fn(pred, y)#误差

        # 反向传播
        optimizer.zero_grad()  # 清空梯度
        loss.backward()        # 算梯度，利用微积分里的链式法则，自动算出么每个参数对误差的影响
        optimizer.step()       # 更新参数

        # 每 300 个 batch 打印一下进度
        if batch % 300 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{len(dataloader.dataset):>5d}]")

# 5. 定义测试函数
def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()#开始测试
    test_loss, correct = 0, 0
    with torch.no_grad():#无需更新数据计算影响关闭自动求导加快运行速度
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()#pred.argmax(1)找出得分最大的一个；==y看预测等不等于真实；correct求对的次数
    test_loss /= num_batches#平均误差
    correct /= size#准确率
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

# 6. 开始训练 (跑 3 轮)
epochs = 3
for t in range(epochs):
    print(f"-------------------------------\nEpoch {t+1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)#学习
    test(test_dataloader, model, loss_fn)#检查学习成果
print("训练结束！")