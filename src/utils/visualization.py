import matplotlib.pyplot as plt
import torch
import numpy as np
import os
from typing import List, Optional

def plot_training_history(
        train_losses: List[float],
        val_losses: List[float],
        train_accuraacies: List[float],
        val_accuracies: List[float],
        save_path: Optional[str]=None
):
    """
    绘制训练历史

    Args:
        train_losses：训练损失
        val_losses: 验证损失
        train_accuracies: 训练准确率
        val_accuracies: 验证准确率
        save_path: 保存路径
    """
    fig,(ax1,ax2) = plt.subplots(1,2,figsize=(15,5))

    # 绘制损失
    epochs = range(1,len(train_losses) + 1)
    ax1.plot(epochs, train_losses,'b-',label='Train Loss')
    ax1.plot(epochs, val_losses, 'r-',label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # 绘制准确率
    ax2.plot(epochs,train_accuraacies,'b-',label='Training Accuracy')
    ax2.plot(epochs,val_accuracies, 'r-',label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy %')
    ax2.legend()
    ax2.grid(True)

    # 自动调整子图的参数，使子图适合图像区域，它的作用是避免子图之间的重合，确保标题，轴标签不会被截断
    plt.tight_layout()

    """
    plt.savefig()关键参数注释
        plt.savefig(
            save_path， 保存路径
            dpi=300, 分辨率（每英寸点数），高质量输出
            bbox_inches=tight,自动剪裁空白边缘
            facecolor=white, 图形背景色
            edgecolor=none 边框颜色
            format=png 文件格式，自动从扩展名推断
        )
    """
    if save_path:
        plt.savefig(save_path,dpi=300,bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def visualize_predictions(
        model: torch.nn.Module,
        data_loader,
        device: torch.device,
        num_samples: int = 10,
        save_path: Optional[str]=None
):
    """
    可视化预测结果
    
    Args:
        model:模型
        data_loader:数据加载器
        device: 设备
        num_samples: 样本数量
        save_path: 保存路径
    """
    # 模型为评估模式
    """
    model.eval() 设置模型为评估模式，影响特定层的行为：
        dropout层：被禁用，（不再随机丢弃神经元）
        batchNorm层：使用训练阶段计算的运行均值和方差，而不是当前批次的统计量（使用固定统计量）
    """
    model.eval()

    # 获取一批数据
    """
    iter(data_loader) 创建数据加载器迭代器
        作用：
            从数据加载器（data_loader)创建一个迭代器
            允许使用next() 函数逐个获取批次数据
    """
    data_iter = iter(data_loader)
    images,labels=next(data_iter)

    #预测 (在评估模式下，通常不需要计算梯度，所以用no_grad上下文管理器)
    with torch.no_grad():
        images = images.to(device)
        outputs = model(images)
        _,predicted = torch.max(outputs,1)
    
    # 转换为CPU numpy数组
    images = images.cpu().numpy()
    labels = labels.cpu().numpy()
    predicted = predicted.cpu().numpy()

    # 绘制
    fig,axes = plt.subplots(2,5,figsize=(15,6))
    axes = axes.ravel()

    for i in range(min(num_samples,len(images))):
        axes[i].imshow(images[i].squeeze(), cmap='gray')
        axes[i].set_title(f'True: {labels[i]},Pred:{predicted}')
        axes[i].axis('off')

        # 标记错误预测
        if labels[i] != predicted[i]:
            axes[i].title.set_color('red')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path,dpi=300,bbox_inches='tight')
        plt.close()
    else:
        plt.show()


