"""训练 回调函数"""
import os
import torch
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class EarlyStopping:
    """早停回调"""

    def __init__(self, patience: int= 7, min_delta: float =0, restore_base_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_base_weights = restore_base_weights

        self.counter = 0
        self.best_score  = None
        self.early_stop = False
        self.best_weights = None

    def __call__(self,val_loss:float, model: torch.nn.Module):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            logger.info(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_base_weights:
                    self.restore_checkpoint(model)
        else:
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0
              
    def save_checkpoint(self,model:torch.nn.Module):
        """
        保存最佳权重
        torch的state_dict()方法返回模型的所有参数(权重和偏置)的字典
        copy()创建状态字典的深拷贝，防止原始权重被修改时影响保存的副本
        """
        self.best_weights = model.state_dict().copy()

    def restore_checkpoint(self,model: torch.nn.Module):
        """
        恢复最佳权重
        is not None 确保权可用
        model.load_state_dict(self.best_weights)将保存的权重加载到模型中
        """
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)
            logger.info("在保存好的最佳权重中,恢复了最佳权重")

class ModelCheckpoint:
    """模型保存回调"""
    def __init__(self, filepath: str,monitor: str = 'val_loss', save_best_only: bool=True):
        self.filepath = filepath
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.best_score = None

        # 确保目录存在
        os.makedirs(os.path.dirname(filepath),exist_ok=True)

    def __call__(self, score: float, model:torch.nn.Module, epoch: int):
        if self.save_best_only:
            if self.best_score is None or score < self.best_score:
                self.best_score = score
                self.save_model(model,epoch)
            else:
                self.save_model(model,epoch)
        
    def save_model(self, model: torch.nn.Module,epoch:int):
        """保存模型"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'best_score': self.best_score
        }

        torch.save(checkpoint,self.filepath)
        logger.info(f"model save to {self.filepath}")


        
        