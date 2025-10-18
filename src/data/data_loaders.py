# 数据加载模块

import logging
from typing import Tuple, Optional
from torch.utils.data import DataLoader, random_split
from torchvision import datasets

from .transforms import get_mnist_transforms

# __name__   自动显示模块路径
logger = logging.getLogger(__name__)

def get_mnist_data_loaders(
        data_dir: str = "./data",
        batch_size: int = 128,
        num_workers: int = 4,
        train_val_split: float = 0.8,
        shuffle: bool = True
) -> Tuple[DataLoader, DataLoader,DataLoader]:
    """
    创建MNIST数据加载器

    Args:
        data_dir: 数据目录
        batch_size: 批次大小
        num_workers: 数据加载工作进程数
        train_val_split：训练验证分隔比例
        shuffle：是否打乱数据 
    """
    try:
        # 获取数据变化
        train_transform = get_mnist_transforms('train')
        test_transform = get_mnist_transforms('test')

        # 加载训练数据集
        train_val_dataset = datasets.MNIST(
            data_dir, train=True,download=True,transform=train_transform
        ) 

        # 分割训练集和验证集
        train_size = int(train_val_split*len(train_val_dataset))
        val_size = len(train_val_dataset) - train_size

        train_dataset, val_dataset = random_split(
            train_val_dataset,[train_size,val_size  ]
        )

        # 为验证集设置验证变化
        val_dataset.dataset.transform = test_transform

        # 加载测试数据集
        test_dataset = datasets.MNIST(
            data_dir,train=False,download=True,transform=test_transform
        )

        logger.info(f"训练集大小：{len(train_dataset)}")
        logger.info(f"验证集大小：{len(val_dataset)}")
        logger.info(f"测试集大小：{len(test_dataset)}")

        # 创建数据加载器
        train_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True #固定内存
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

        return train_loader, val_loader, test_loader
    except Exception as e:
        logger.error(f"创建数据加载器失败：{e}")