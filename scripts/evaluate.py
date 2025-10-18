"""
评估脚本
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__),'..'))

import torch
import argparse
from src.data.data_loaders import get_mnist_data_loaders
from src.models.mnist_model import MNISTModel
from src.utils.config import ConfigManager
from src.utils.visualization import visualize_predictions

def evaluate_model(model_path,config_path):
    """评估模型"""
    # 加载配置
    config_manager = ConfigManager(config_path)
    config = config_manager.config

    # 加载数据加载器
    _,_,test_loader = get_mnist_data_loaders(
        data_dir=config['data']['data_dir'],
        batch_size=config['data']['batch_size']
    )

    # 创建模型
    model = MNISTModel(config['model'])

    # 加载模型权重
    """
    torch.load()：
        从指定路径加载检查点文件
        返回一个字典，包含保存的各种状态
    checkpoint['model_state_dict']:
        从检查点字典中提取模型的状态字典
        状态字典包含模型的所有可学习的参数（权重和偏置）
    model.load_state_dict:
        将加载的状态字典应用到当前模型实例，
        恢复模型的权重参数
    """
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    # 将模型设为评估模型
    model.eval()

    # 评估
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _,predicted = torch.max(outputs.data,1)
            total +=target.size(0)
            correct += (predicted == target).sum().item()

    accuracy = 100*correct/total
    print(f'测试集准确率：{accuracy:.2f}%')

    # 可视化一些预测
    visualize_predictions(
        model=model,
        data_loader=test_loader,
        device=device,
        save_path=os.path.join(
            config['output']['visualization_dir'],
            'predictions.png'
        )
    )

if __name__ == '__main__':
    """
    argparse.ArgumentParser：
        用于定义和解析命令行参数，让python 脚本可以接受用户输入的参数
    """
    parser = argparse.ArgumentParser(description='评估MNIST模型')
    parser.add_argument('--model', type=str, required=True,help='模型文件路径')
    parser.add_argument('--config', type=str, default='configs/base.yaml',help='配置文件路径')

    args = parser.parse_args()
    evaluate_model(args.model,args.config)



