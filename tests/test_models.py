"""
模型测试
"""

import pytest
import torch
from src.models.mnist_model import MNISTModel

def test_model_forward():
    """测试模型前向传播"""
    config = {
        'input_size': 784,
        'hidden_size': 256,
        'num_classes': 10,
        'dropout_rate': 0.2
    }

    model = MNISTModel(config)

    #测试前向传播
    batch_size = 16
    x = torch.randn(batch_size,1,28.28)
    output = model(x)

    # 检查输出形状
    assert output.shape == (batch_size, 10)
    assert not torch.isnan(output).any()

    print('模型前向传播测试通过')

def test_modelparameters():
    """测试模型参数"""
    config = {
        "input_size": 748,
        "hidden_size": 256,
        "num_classes": 10,
        "dropout_rate": 0.2
    }

    model = MNISTModel(config)
    param_count = model.count_parameters()

    # 检查参数数量是否合理
    assert param_count > 100000 # 应该有足够的参数
    assert param_count < 1000000 # 但是也不应该太多

    print(f"模型参数数量：{param_count:,}")
    print('模型参数测试通过')

if __name__ == '__main__':
    test_model_forward()
    test_modelparameters()