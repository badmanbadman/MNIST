# 数据变换模块

from torchvision import transforms
from typing import Dict, Any
# 定义数据变换管道
def get_mnist_transforms(phase: str = 'train') -> transforms.Compose:
    if phase == 'train':
        return transforms.Compose([
            transforms.ToTensor(),  # 转化为张量，同时将值从[0,255]缩放到[0,1]
            transforms.Normalize(   # 标准化
                (0.1307,),          # ImageNet的均值
                (0.3081,)           # ImageNet的标准差
                ),
            transforms.RandomRotation(5), # 随机旋转
            transforms.RandomAffine( # 随机仿射变换
                degrees=0,  # 旋转角度范围（度），0表示不旋转
                translate=(0.1,0.1)  # 平移范围：(水平平移范围, 垂直平移范围)
                )
        ])
    else: #test
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,),(0.3081,))
        ])