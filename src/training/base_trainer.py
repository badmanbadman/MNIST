"""
训练器基类
"""

import torch
import torch.nn as nn # 神经网络模块
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Any,List, Optional
import time
import os
import logging

from .metrics import Accuracy
from .callbacks import EarlyStopping, ModelCheckpoint

logger = logging.getLogger(__name__)

class BaseTrainer:
    """
    训练器基类
    """

    def __init__(
            self,
            model: nn.Module,
            train_loader,
            val_loader,
            config: Dict[str,Any] = None,
            device: Optional[str] =None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config

        # 设备设置 - 修复：正确处理 "auto"
        if device is None:
            device = config['training'].get('device', 'auto')
        
        # 将 "auto" 转换为实际设备
        if device == 'auto':
            if torch.cuda.is_available():
                device = 'cuda'
                logger.info("检测到CUDA，使用GPU进行训练")
            else:
                device = 'cpu'
                logger.info("未检测到CUDA，使用CPU进行训练")
                
        self.device = torch.device(device)
        self.model.to(self.device)

        # 训练组件
        self.optimizer = model.get_optimizer(config['training']) 
        self.scheduler = model.get_scheduler(self.optimizer, config['training'])
        self.criterion = nn.CrossEntropyLoss() #余弦嵌入损失

        # 指标
        self.train_accuracy = Accuracy()
        self.val_accuracy = Accuracy()

        # 训练状态
        self.current_epoch = 0
        self.base_val_loss = float('inf') # 初始化为无穷大
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.train_accuracies: List[float] = []
        self.val_accuracies: List[float] = []

        # 回调函数
        self.early_stopping=EarlyStopping(
            patience=config['training'].get('early_stopping_patience',5)
        )
        self.model_checkpoint = ModelCheckpoint(
            filepath=os.path.join(config['output']['model_dir'],'best_model.pth'),
            save_best_only=config['output'].get('save_best_only',True)
        )

        # 日志和可视化
        self.setup_logging()
        self.set_tensorboard()

        logger.info(f'训练器初始化完成，使用设备：{self.device}')
        logger.info(f'模型参数数量：{model.count_parameters():,}')

    def setup_logging(self):
        """设置日志"""
        log_dir = self.config['logging']['log_dir']
        os.makedirs(log_dir,exist_ok=True)
    
    def set_tensorboard(self):
        """设置TensorBoard"""
        if self.config['logging'].get('use_tensorboard',False):
            log_dir = os.path.join(
                self.config['logging']['log_dir'],
                self.config['logging']['experiment_name']
            )
            self.writer = SummaryWriter(log_dir=log_dir)
        else:
            self.writer = None

    def train_epoch(self) -> Dict[str,float]:
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        self.train_accuracy.reset()

        start_time = time.time()

        for batch_idx,(data,target) in enumerate(self.train_loader):
            """
            batch_idx：批次的索引
            enumerate()：
                返回（索引，数据）对，
                data: 输入的数据（如图像）
                target: 对应的标签
            .to(self.device):
                设备转移：将数据和标签移动到指定的设备（如GPU或CPU）
            """
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()  # 将模型参数梯度清零，防止梯度多次反向传播中积累
            output = self.model(data)
            loss = self.criterion(output,target)
            loss.backward() # 执行反向传播
            self.optimizer.step() # 更新参数（基于上面的反向传播结果）

            running_loss += loss.item()
            self.train_accuracy.update(output,target)

            if batch_idx % 100 == 0:
                logger.info(
                    f'Train Epoch: {self.current_epoch}'
                    f'[{batch_idx*len(data)}/{len(self.train_loader.dataset)}'
                    f'({100*batch_idx/len(self.train_loader):.0f}%)]'
                    f'\tLoss:{loss.item():.6f}'
                )

        epoch_loss = running_loss/len(self.train_loader)
        epoch_accuracy = self.train_accuracy.compute()
        epoch_time = time.time() - start_time

        metrics = {
            'loss': epoch_loss,
            'accuracy': epoch_accuracy,
            'time': epoch_time
        }

        return metrics
    
    def validate(self) -> Dict[str,float]:
        """验证模型"""
        self.model.eval()
        val_loss = 0.0
        self.val_accuracy.reset()

        """
        with torch.no_grad()
        禁止梯度计算,节省内存和计算资源
        表示在下面代码块中的内容都不会去计算梯度，也不会构建计算图，
        （计算图： 记录了从输入到输出的所有计算操作。在深度学习中，计算图用于自动计算梯度。）
        内存节省：不保存中间结果，减少内存占用
        计算加速：避免不必的梯度计算
        正确性： 防止验证数据影响模型参数

        """
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                val_loss += self.criterion(output,target).item()
                self.val_accuracy.update(output,target)
        
        val_loss /= len(self.val_loader)
        val_accuracy = self.val_accuracy.compute()

        metrics = {
            'loss': val_loss,
            'accuracy': val_accuracy
        }

        return metrics
    
    def train(self, epochs: Optional[int] = None):
        """完整训练流程"""
        if epochs is None:
            epochs = self.config['training']['epochs']

        logger.info(f'开始训练，总轮次：{epochs}')

        for epoch in range(1,epochs+1):
            self.current_epoch = epoch

            # 训练阶段
            train_metrics = self.train_epoch()
            self.train_losses.append(train_metrics['loss'])
            self.train_accuracies.append(train_metrics['accuracy'])

            # 验证阶段
            val_metrics = self.validate()
            self.val_losses.append(val_metrics['loss'])
            self.val_accuracies.append(val_metrics['accuracy'])

            # 学习率调度
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()
                
            # 记录指标
            self.log_metrics(train_metrics, val_metrics, epoch)

            # 保存最佳模型
            self.model_checkpoint(val_metrics['loss'],self.model,epoch)

            # 早停检查
            self.early_stopping(val_metrics['loss'], self.model)
            if self.early_stopping.early_stop:
                logger.info("Early stopping triggered")
                break
            logger.info(
                f'Epoch {epoch}/{epochs}'
                f'Train Loss:{train_metrics["loss"]:.4f}'
                f'Train Acc:{train_metrics["accuracy"]:.2f}%'
                f'val Loss:{val_metrics["loss"]:.4f}'
                f'Val Acc:{val_metrics["accuracy"]:.2f}%'
                f'Time:{train_metrics['time']}'
            )
        
        # 训练结束
        if self.writer is not None:
            self.writer.close()
        logger.info("训练完成")

    def log_metrics(self, train_metrics: Dict[str,float], val_metrics: Dict[str,float], epoch:int):
        """记录指标到TensorBoard"""
        if self.writer is not None:
            self.writer.add_scalar('Loss/train',train_metrics['loss'], epoch)
            self.writer.add_scalar('Loss/val',val_metrics['Loss'], epoch)
            self.writer.add_scalar('Accuracy/train',train_metrics['accuracy'],epoch)
            self.writer.add_scalar('Accuracy/val',val_metrics['accuracy'],epoch)

            # 记录学习率
            for param_group in self.optimizer.param_groups:
                self.writer.add_scalar('learninRate', param_group['lr'], epoch)




        
        