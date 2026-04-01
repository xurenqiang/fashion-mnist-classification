import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# 导入刚才我们写的两个模型
from models import SimpleMLP, SimpleCNN

def train_and_eval(model, train_loader, test_loader, epochs, device, model_name=""):
    """通用的训练与评估引擎"""
    print(f"\n--- 开始训练 {model_name} ---")
    model = model.to(device)
    # 定义损失函数：多分类交叉熵
    criterion = nn.CrossEntropyLoss()
    # 定义优化器：Adam（学习率 0.001）
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 记录每个 epoch 的指标，用于最后画图
    history = {"train_loss": [], "test_acc": []}

    for epoch in range(epochs):
        # 1. 训练模式
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # 核心五步：清零 -> 前向 -> 计算损失 -> 反向传播 -> 更新权重
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
        
        avg_train_loss = running_loss / len(train_loader)
        history["train_loss"].append(avg_train_loss)

        # 2. 评估模式（禁止计算梯度，大幅度节省内存和加速计算）
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                # 获取概率最大的预测类别索引
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        history["test_acc"].append(accuracy)

        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_train_loss:.4f} | Test Acc: {accuracy:.2f}%")

    return history

def plot_results(history_mlp, history_cnn):
    """绘制性能对比图表"""
    epochs = range(1, len(history_mlp["train_loss"]) + 1)
    
    plt.figure(figsize=(12, 5))

    # 子图1：训练集损失下降曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history_mlp["train_loss"], label='MLP Loss', marker='o')
    plt.plot(epochs, history_cnn["train_loss"], label='CNN Loss', marker='s')
    plt.title('Training Loss per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # 子图2：测试集准确率上升曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history_mlp["test_acc"], label='MLP Accuracy', marker='o')
    plt.plot(epochs, history_cnn["test_acc"], label='CNN Accuracy', marker='s')
    plt.title('Test Accuracy per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)

    # 保存图片而不直接展示（WSL 下有时候直接 plt.show() 会因为没有图形界面卡住）
    plt.tight_layout()
    plt.savefig("result_comparison.png")
    print("\n[完成] 训练曲线已保存为 result_comparison.png，请在 VS Code 中点击查看！")

if __name__ == "__main__":
    # 配置设备：优先使用 GPU (CUDA)，否则使用 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用的计算设备: {device}")

    # 数据集变换：必须转为 Tensor 并且将像素值缩放到 0~1
    transform = transforms.Compose([transforms.ToTensor()])

    print("正在下载并加载 Fashion-MNIST 数据集...")
    # 加载训练集
    train_dataset = torchvision.datasets.FashionMNIST(
        root='./data', train=True, download=True, transform=transform
    )
    # 加载测试集
    test_dataset = torchvision.datasets.FashionMNIST(
        root='./data', train=False, download=True, transform=transform
    )

    # 配置 DataLoader，控制内存和计算开销 (num_workers=0 为单线程，最省内存)
    batch_size = 64
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # 超参数：为了演示，只训练 5 个 Epoch（你可以根据电脑性能改大到 10 或 15）
    num_epochs = 5

    # --- 阶段一：训练 MLP ---
    mlp = SimpleMLP()
    mlp_history = train_and_eval(mlp, train_loader, test_loader, num_epochs, device, model_name="MLP")

    # --- 阶段二：训练 CNN ---
    cnn = SimpleCNN()
    cnn_history = train_and_eval(cnn, train_loader, test_loader, num_epochs, device, model_name="CNN")

    # --- 阶段三：对比画图 ---
    plot_results(mlp_history, cnn_history)