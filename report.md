# Task1 任务报告：简单的神经网络运算框架实现

## 1. 任务概述

1. 使用 `python3` 作为运行环境。
2. 在项目本地虚拟环境 `.venv` 中安装必要依赖。
3. 使用 `numpy` 作为底层数值计算库。

## 2. 设计目标

1. 支持神经网络参数管理。
2. 支持层的前向传播与反向传播。
3. 支持最基础的损失函数。
4. 支持参数更新。
5. 支持将多个层组合为一个模型。
6. 支持至少一个回归任务和一个分类任务训练成功。

总的来说，就是搭建一个可以复用的微型神经网络框架。

## 3. 总体设计思路

### 3.1 为什么采用 `numpy`

神经网络的核心计算本质上就是矩阵和向量运算，所以使用 `numpy.ndarray` 作为统一数据结构，用矩阵乘法、广播、逐元素运算来完成主要计算。

### 3.2 为什么手写反向传播

虽然用了 `numpy`，但项目中没有借助自动求导库，而是选择写出：

1. `forward()`
2. `backward()`
3. 参数梯度的计算过程

这样可以清楚体现：

1. 神经网络每一层是如何计算输出的。
2. 梯度是如何从损失逐层回传的。
3. 参数是如何用梯度下降更新的。

## 4. 项目结构

项目结构如下：

```text
task1/
├── .venv/
├── README.md
├── report.md
├── requirements.txt
├── examples/
│   ├── __init__.py
│   ├── linear_regression_demo.py
│   └── xor_demo.py
├── simple_nn/
│   ├── __init__.py
│   ├── core.py
│   ├── layers.py
│   ├── losses.py
│   ├── ops.py
│   └── optim.py
└── tests/
    └── test_framework.py
```

各模块职责如下：

1. `simple_nn/core.py`
   - 定义 `Parameter` 与 `Module`。
   - 负责参数、梯度和模块统一接口。

2. `simple_nn/ops.py`
   - 定义输入形状检查与参数初始化辅助函数。
   - 包括 `ensure_2d()`、`ensure_same_shape()`、`glorot_uniform()`。

3. `simple_nn/layers.py`
   - 实现网络层。
   - 包括 `Linear`、`ReLU`、`Sigmoid`、`Tanh`、`Sequential`。

4. `simple_nn/losses.py`
   - 实现损失函数。
   - 包括 `MSELoss`、`BinaryCrossEntropyLoss`。

5. `simple_nn/optim.py`
   - 实现优化器 `SGD`。

6. `examples/`
   - 线性回归与 XOR 训练样例。

7. `tests/`
   - 自动化测试，验证框架能实际收敛。

## 5. 核心抽象设计

### 5.1 Parameter

`Parameter` 是可训练参数对象，包含两个成员：

1. `data`
   - 参数值。
   - 使用 `numpy.ndarray` 保存。

2. `grad`
   - 参数梯度。
   - 形状与 `data` 一致。

当训练过程执行反向传播后，每个可训练层都会把自己的梯度写入对应的 `Parameter.grad`，优化器随后根据这些梯度更新参数。

### 5.2 Module

`Module` 是所有层和模型容器的基类，统一定义如下接口：

1. `forward(inputs)`
2. `backward(grad_output)`
3. `parameters()`
4. `zero_grad()`
5. `train() / eval()`

这一设计思路与主流深度学习框架一致：每个网络组件都作为模块存在，并暴露统一接口。

### 5.3 Sequential

`Sequential` 用于把多个层顺序拼接成一个完整模型。  
前向传播时：

```text
输入 -> 第1层 -> 第2层 -> ... -> 第n层 -> 输出
```

反向传播时则按相反顺序回传梯度：

```text
输出梯度 -> 第n层 -> ... -> 第2层 -> 第1层
```

这使得模型搭建非常直接，便于编写训练脚本。

## 6. 核心数学实现

### 6.1 Linear 线性层

线性层前向传播公式：

```text
Y = XW + b
```

其中：

1. `X`：输入，形状 `(batch_size, in_features)`
2. `W`：权重，形状 `(in_features, out_features)`
3. `b`：偏置，形状 `(out_features,)`
4. `Y`：输出，形状 `(batch_size, out_features)`

反向传播公式：

```text
dW = X^T · dY
db = sum(dY, axis=0)
dX = dY · W^T
```

为了完成这一步，线性层在前向传播时缓存输入 `X`。

### 6.2 ReLU

前向传播：

```text
ReLU(x) = max(0, x)
```

反向传播：

```text
ReLU'(x) = 1  (x > 0)
ReLU'(x) = 0  (x <= 0)
```

### 6.3 Sigmoid

前向传播：

```text
sigmoid(x) = 1 / (1 + e^(-x))
```

反向传播：

```text
sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
```

### 6.4 Tanh

前向传播：

```text
tanh(x)
```

反向传播：

```text
1 - tanh(x)^2
```

### 6.5 MSE 损失

均方误差适用于回归任务：

```text
L = mean((pred - target)^2)
```

梯度为：

```text
dL/dpred = 2 * (pred - target) / N
```

其中 `N` 为预测张量总元素个数。

### 6.6 二元交叉熵损失

用于二分类任务：

```text
L = -mean(y log p + (1 - y) log(1 - p))
```

梯度为：

```text
dL/dp = (p - y) / (p(1 - p)N)
```

### 6.7 SGD 优化器

参数更新公式：

```text
parameter = parameter - learning_rate * gradient
```

## 7. 训练流程

每轮训练都采用以下标准步骤：

1. `predictions = model.forward(features)`
2. `loss = criterion.forward(predictions, targets)`
3. `model.zero_grad()`
4. `grad_loss = criterion.backward()`
5. `model.backward(grad_loss)`
6. `optimizer.step()`

## 8. 验证任务一：线性回归

### 8.1 数据设计

构造二维输入、一维输出的数据集，真实函数为：

```text
y = 3x1 - 2x2 + 1
```

模型结构：

```text
Sequential(Linear(2, 1))
```

损失函数：

```text
MSELoss
```

优化器：

```text
SGD(learning_rate=0.05)
```

### 8.2 实际运行结果

日志结果：

```text
[Linear Regression] epoch=   1, loss=16.815953
[Linear Regression] epoch= 150, loss=0.005831
[Linear Regression] epoch= 300, loss=0.000021
[Linear Regression] epoch= 450, loss=0.000000
...
[Linear Regression] epoch=1500, loss=0.000000
```

最终预测：

```text
[1.0]
[4.0]
[-1.0]
[2.0]
[5.0]
[8.0]
[3.0]
[11.0]
```

### 8.3 结果分析

说明：

1. 线性层的前向传播是正确的。
2. 线性层的反向传播是正确的。
3. MSE 损失及其梯度实现正确。
4. SGD 参数更新有效。

## 9. 验证任务二：XOR 分类

### 9.1 数据与模型

XOR 问题是经典的非线性可分问题：

```text
(0, 0) -> 0
(0, 1) -> 1
(1, 0) -> 1
(1, 1) -> 0
```

模型结构：

```text
Sequential(
    Linear(2, 4),
    Tanh(),
    Linear(4, 1),
    Sigmoid(),
)
```

损失函数：

```text
BinaryCrossEntropyLoss
```

优化器：

```text
SGD(learning_rate=1.0)
```

### 9.2 实际运行结果

日志结果：

```text
[XOR] epoch=   1, loss=0.705875
[XOR] epoch= 600, loss=0.004682
[XOR] epoch=1200, loss=0.002121
[XOR] epoch=1800, loss=0.001368
...
[XOR] epoch=6000, loss=0.000393
```

最终预测：

```text
[0.0]
[0.9996]
[0.9996]
[0.0007]
```

最终损失：

```text
0.00039250
```

### 9.3 结果分析

该实验说明：

1. 单层线性模型之外，多层模型组合机制正常。
2. 激活函数 `Tanh` 与 `Sigmoid` 的前后向实现正常。
3. 二元交叉熵损失正常工作。
4. 框架具备处理非线性分类问题的能力。 

## 10. 自动化测试

为确保结果不是偶然现象，本项目增加了自动化测试文件：

```text
tests/test_framework.py
```

测试包括：

1. 线性回归最终损失足够低。
2. 线性回归预测值与真实值接近。
3. XOR 最终损失低于阈值。
4. XOR 四个输入样本预测类别正确。

实际结果：

```text
test_linear_regression_converges ... ok
test_xor_converges ... ok
```

说明当前框架实现通过了本地功能验证。

## 11. 已完成内容

本任务已经完成以下工作：

1. 基于 `numpy` 实现张量运算框架基础。
2. 实现 `Parameter` 与 `Module` 两个核心抽象。
3. 实现 `Linear`、`ReLU`、`Sigmoid`、`Tanh`。
4. 实现 `Sequential` 模型容器。
5. 实现 `MSELoss` 与 `BinaryCrossEntropyLoss`。
6. 实现 `SGD` 优化器。
7. 编写线性回归训练示例。
8. 编写 XOR 分类训练示例。
9. 编写自动化测试。
10. 编写 README 与本任务报告。