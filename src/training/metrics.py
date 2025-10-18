# 评估指标
import torch
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

class Metric:
    """指标基类"""
    # 实例初始化的时候会被调用
    def __init__(self, name:str):
        self.name = name
        self.reset()

    def reset(self):
        """重置指标状态"""
        pass
    
    def update(self,outputs: torch.Tensor, targets: torch.Tensor):
        """更新指标状态"""
        pass

    def compute(self) ->float:
        """计算指标值"""
        pass

    # 调用实例的时候会被调用,
    def __call__(self, outputs:  torch.Tensor, targets: torch.Tensor) -> float:
        self.update(outputs, targets)
        return self.compute()

class Accuracy(Metric):
    """准确率指标"""
    def __init__(self):
        super().__init__("accuracy")
        self.reset()
        
    def reset(self):
        self.correct = 0
        self.total = 0
    
    def update(self,outputs: torch.Tensor, targets:torch.Tensor):
        """
        入参:
        outputs: 模型的输出
        targets: 真实标签
        1.使用torch.max获取每个样本的预测类别(即最大值的索引),对于torch返回2个值,第一个是最大值,第二个是最大值索引
        2.增加总样本数,即当前批次的大小(targets的第0为维大小)
        在深度学习数据加载中，数据的典型形状是：
            # 输入数据: [batch_size, channels, height, width]
            # 对于 MNIST: [64, 1, 28, 28] - 64个样本，1个通道，28x28像素
            targets.size(0) = 批次大小（样本数量）
            targets.size() 的其他维度取决于具体任务
        3.计算当前批次中预测正确的样本数,并累加到correct中
        """
        _,predicted = torch.max(outputs.data,1)
        self.total += targets.size(0)
        self.correct +=(predicted == targets).sum().item()
        
    def compute(self) -> float:
        if self.total == 0:
            return 0.0
        return 100.0*self.correct / self.total

class Precision(Metric):
    """精确率指标"""

    def __init__(self, num_classes: int, average: str = 'macro'):
        super().__init__('precision')
        self.num_classes = num_classes
        self.average = average
        self.reset()
    
    def reset(self):
        self.true_positives = [0]*self.num_classes
        self.false_positives = [0]*self.num_classes
    
    def update(self, outputs: torch.Tensor, targets:torch.Tensor):
        _,predicted = torch.max(outputs.data,1)

        for i in range(self.num_classes):
            self.true_positives[i] += ((predicted == i) & (targets == i)).sum().item()
            self.false_positives[i] +=((predicted == i) & (targets == i)).sum().item()

    def compute(self) -> float:
        Precisions = []
        for i in range(self.num_classes):
            if self.true_positives[i] + self.false_positives[i] == 0:
                Precisions.append(0.0)
            else:
                Precisions.append(
                    self.true_positives[i] / (self.true_positives[i] + self.false_positives[i])
                )
        
        if self.average == 'macro':
            return sum(Precisions) / len(Precisions) *100
        else:
            total_tp = sum(self.true_positives)
            total_fp = sum(self.false_positives)
            if total_tp + total_fp == 0:
                return 0.0
            return total_tp / (total_tp + total_fp) * 100 

class Recall(Metric):
    """召回率指标"""
    pass

class F1Score(Metric):
    """F1分数指标"""
    pass