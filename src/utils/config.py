"""
配置管理
"""
import yaml
import os
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class ConfigManager:
    """配置管理器"""
    def __init__(self,config_path: str, overrides: Optional[Dict[str, Any]] =None):
        self.config_path = config_path
        self.config = self._load_config(config_path)

        if overrides:
            self._update_config(overrides)
        
        self._setup_paths()

    def _load_config(self,config_path: str) -> Dict[str,Any]:
        if not os.path.exists(config_path):
            raise FileNotFoundError(f'配置文件不存在：{config_path}')
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        logger.info(f"加载配置文件：{config_path}")
        return config
    
    def _update_config(self, overrides: Dict[str, Any]):
        """更新配置"""
        for key, value in overrides.items():
            keys = key.split('.')
            current = self.config

            for k in keys[:-1]:
                if k not in current:
                    current[k]={}
                current = current[k]
            
            current[keys[-1]] = value
            logger.info(f'覆盖配置：{key} = {value}')

    def _setup_paths(self):
        """设置路径"""
        # 确保所有必要的目录存在

        paths = [
            self.config['data']['data_dir'],
            self.config['output']['model_dir'],
            self.config['output']['visualization_dir'],
            self.config['logging']['log_dir']
        ]

        for path in paths:
            os.makedirs(path, exist_ok=True)

    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值"""
        keys = key.split('.')
        current = self.config

        for k in keys:
            if isinstance(current, dict) and k in current:
                current = current[k]
            else:
                return default
        
        return current
    
    def save(self, save_path: str):
        """保存配置"""
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        
        logger.info(f'配置保存到：{save_path}')

