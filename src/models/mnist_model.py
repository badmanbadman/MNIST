"""
MNIST分类模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any

from .base_model import BaseModel

class MNISTModel(BaseModel):
    """
    MNIST手写数字分类模型
    """

    def _build_model(self):
      """构建模型架构"""
      input_size = self.config.get("input_size", 784) # 默认的MNIST输入
      hidden_size = self.config.get("hidden_size",256) # 隐藏层大小
      num_classes = self.config.get("num_classes",10)   # 输出类别数
      dropout_rate = self.config.get("dropout_rate", 0.2) # Dropout比率

      self.features = nn.Sequential(
        # 第1层: 输入层 → 隐藏层
        nn.Flatten(),#  输入展平
        nn.Linear(input_size,hidden_size), # 全连接层
        nn.BatchNorm1d(hidden_size), # 批量归一化
        nn.ReLU(inplace=True), # 激活函数
        nn.Dropout(dropout_rate),# Dropout正则化[随机丢点数据(防止过拟合)]

        # 第二层:隐藏层 ->隐藏层/2
        nn.Linear(hidden_size,hidden_size//2), # 维度减半
        nn.BatchNorm1d(hidden_size//2),# 批量归一化
        nn.ReLU(inplace=True),# 激活函数
        nn.Dropout(dropout_rate),# Dropout正则化

        # 第三层: 隐藏层/2 -> 隐藏层/4
        nn.Linear(hidden_size//2,hidden_size//4), # 维度减半
        nn.BatchNorm1d(hidden_size//4),# 批量归一化
        nn.ReLU(inplace=True),# 激活函数
        nn.Dropout(dropout_rate) # Dropout正则化
      )

      self.classifier = nn.Linear(hidden_size//4,num_classes)

      # 初始化权重
      self._initialize_weights()

    def _initialize_weights(self):
        """
        初始化模型权重
        self.modules()
        作用:递归遍历模型种的所有子模块
        返回:生成器,包含模型种的所有层(包括嵌套层)
        """
        for module in self.modules():
            """
            # 线性层的初始化
            kaiming_normal初始化
            原理: 也成为He初始化,专门为ReLU激活函数设计
            数学公式: 取正太分布采样
            mode='fan_out': 使用输出维度计算方差
            nolinearity='relu'针对ReLU激活函数优化  
            """
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            # 批归一化层的初始化
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self,x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x:输入张量,形状为[batch_size,1,28,28]
        
        Return:
            torch.Tensor: 输出logits,形状为[batch_size, num_classes]
        """
        features = self.features(x)
        output = self.classifier(features)
        return output