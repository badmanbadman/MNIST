"""
数据模块测试
"""

import pytest
import torch
from src.data.data_loaders import get_mnist_data_loaders

def  test_data_loaders():
    """测试数据加载器"""
    train_loader,val_loader,test_laoder = get_mnist_data_loaders(
        data_dir='./data',
        batch_size=32,
        train_val_split=0.8
    )

    # 检查数据加载器是否创建成功
    assert train_loader is not None
    assert val_loader is not None
    assert test_laoder is not None

    # 检查批次大小
    for data,target in train_loader:
        assert data.shape[0] == 32 # 批次大小
        assert data.shape[1] == 1 # 通道数
        assert data.shape[2] == 28 #高度
        assert data.shape[3] == 28 #宽度
        break
    print('数据加载器测试通过')

if __name__ == '__main__':
    test_data_loaders()