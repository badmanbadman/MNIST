# 模型基类
import torch
import torch.nn as nn
from abc import abstractmethod
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class BaseModel(nn.Module):
    """
    所有模型的抽象基类
    """

    def __init__(self, config: Dict[str,Any]):
        super().__init__()
        self.config = config
        self._build_model()

    @abstractmethod
    def _build_model(self):
        """子类必须实现模型构建逻辑"""
        pass

    @abstractmethod
    def get_optimizer(self, training_config:Dict[str,Any]):
        """
        根据配置返回优化器

        Args：
            training_config: 训练配置

        Returns:
            torch.optim.Optimizer: 优化器实例
        """

        optimizer_name = training_config.get("optimizer","adam").lower()
        learning_rate = training_config.get("learning_rate",0.001)
        """
        # Adam 特点：
        # - 自适应学习率（每个参数有不同的学习率）
        # - 内置动量
        # - 通常收敛更快
        # - 对超参数不太敏感
        1.
        # torch.optim.Adam 
        # Adam优化器：一种常用于自适应学习率优化算法
        # 通常是默认的优化器
        # 结合了Momentumm,和RMSProp的优点
        2.
        self.parameters()
        返回模型种的所有可训练参数,
        这个是nn.Module类的方法
        自动收集所有通过 nn.Linear,nn,Conv2d等定义的参数
        3.
        lr=learning_rate
        设置优化器的学习率
        控制参数更新的步长大小
        """
        if optimizer_name == "adam":
            return torch.optim.Adam(self.parameters(), lr=learning_rate)
        # 随机梯度下降（SGD）的优化器
        elif optimizer_name == "sgd":
            return torch.optim.SGD(
                self.parameters(),
                lr=learning_rate,
                momentum=0.9
            )
        else:
            logger.warning(f"未知优化器,{optimizer_name},默认使用Adam")
            return  torch.optim.Adam(self.parameters(), lr=learning_rate)
        
    def get_scheduler(self, optimizer, training_config: Dict[str,Any]):
        """
        根据配置返回学习率调度器

        Args:
            optimizer: 优化器
            training_config: 训练配置

        Return:
            torch.optim.lr_scheduler: 学习率调度器
        """
        scheduler_name = training_config.get("scheduler","").lower()

        """
        StepLR学习率调度器，它每隔step_size个epoch将学习率乘以gamma（即进行学习率衰减）。
        参数：
        optimizer: 要调整学习率的优化器
        step_size: 调整周期，每过step_size个epoch，学习率调整一次
        gamma: 调整系数，学习率会乘以这个系数
        例如，假设初始学习率为0.1，step_size=30，gamma=0.1，那么每30个epoch，学习率就会变为原来的0.1倍。
        """
        if scheduler_name == "step":
            step_size = training_config.get("step_size",10)
            gamma = training_config.get("gamma",0.1)
            return torch.optim.lr_scheduler.StepLR(
                optimizer,step_size=step_size,gamma=gamma
            )
        elif scheduler_name == "plateau":
            """
            optimizer: 要调整学习率的优化器
            mode: 模式，'min'表示当监控的指标停止下降时调整，'max'表示当监控的指标停止上升时调整
            patience: 耐心值，在监控的指标没有改善的连续epoch数后调整学习率
            factor: 调整因子，每次调整学习率时，新学习率 = 旧学习率 * factor
            """
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,mode="min",patience=5,factor=0.5
            )
        else:
            return None

    def count_parameters(self) -> int:
        """
        返回模型参数数量
        所有需要梯度的参数的总数量,也就是模型的可训练参数数量
        p.requires_grad：检查参数是否需要梯度计算（即可训练）
        if p.requires_grad：只统计需要训练的参数
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)