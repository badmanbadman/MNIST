"""
训练脚本入口
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__),'..'))

import torch
import argparse
from src.data.data_loaders import get_mnist_data_loaders
from src.models.mnist_model import MNISTModel
from src.training.base_trainer import BaseTrainer
from src.utils.config import ConfigManager
from src.utils.logging import setup_logging
from src.utils.visualization import plot_training_history

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='MINIST分类模型训练')

    parser.add_argument('--config', type=str, default='config/base.yaml',help='配置文件路径')
    parser.add_argument('--epochs',type=int, default=None, help='训练轮次，覆盖配置文件中的设置')
    parser.add_argument('--batch_size', type=int, default=None, help='批次大小，覆盖配置文件中的设置')
    parser.add_argument('--learning_rate',type=float,default=None, help='学习率，覆盖配置文件中的设置')
    parser.add_argument('--device', type=str,default=None,help='设备，覆盖配置文件中的设置')
    return parser.parse_args()

def main():
    """主函数"""
    # 解析参数

    args = parse_args()

    # 创建配置覆盖
    overrides = {}
    if args.epochs is not None:
        overrides['training.epochs'] = args.epochs
    if args.batch_size is not None:
        overrides['data.batch_size']=args.batch_size
    if args.learning_rate is not None:
        overrides['training.learning_rate'] = args.learning_rate
    if args.device is not None:
        overrides['training.device'] = args.device
    
    # 加载配置
    config_manager = ConfigManager(args.config, overrides)
    config = config_manager.config

    # 设置日志
    setup_logging(
        level=config['logging']['level'],
        log_dir=config['logging']['log_dir'],
        log_file=f'{config["logging"]['experiment_name']}.log'
    )

    print(f'开始MNIST分类训练')
    print(f'实验名称：{config['logging']['experiment_name']}')
    print(f'配置文件：{args.config}')

    # 获取数据加载器
    print('加载数据...')
    train_loader, val_loader, test_loader = get_mnist_data_loaders(
        data_dir=config['data']['data_dir'],
        batch_size=config['data']['batch_size'],
        num_workers=config['data']['num_workers'],
        train_val_split=config['data']['train_val_split'],
        shuffle=config['data']['shuffle']
    )

    # 创建模型
    print('创建模型...')
    model = MNISTModel(config['model'])

    # 创建训练器
    print('创建训练器')
    trainer = BaseTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=config['training'].get('device', 'auto')
    )
    
    # 开始训练
    print('开始训练...')
    trainer.train(epochs=config['training']['epochs'])

    # 绘制训练历史
    plot_training_history(
        trainer.train_losses,
        trainer.val_losses,
        trainer.train_accuracies,
        trainer.val_accuracies,
        save_path=os.path.join(
            config['output']['visualization_dir'],
            'training_history.png'
        )
    )

    print('训练完成')

if __name__ == '__main__':
    main()