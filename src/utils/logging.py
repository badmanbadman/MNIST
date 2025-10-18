"""日志配置"""
import logging
import os 
import sys
from typing import Optional

def setup_logging(
        level: str = 'INFO',
        log_dir: Optional[str]=None,
        log_file: Optional[str]=None
):
    """
    设置日志配置

    Args:
        level: 日志级别
        log_dir: 日志目录
        log_file: 日志文件名
    """

    # 创建格式化器
    # Python logging 模块的格式化字符串，用于定义日志记录的输出格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s -%(message)s'
    )

    # 获取日志记录器
    """getlogger（）：
    方法如果不传参数，返回根 logger
    跟logger是所有其他logger的祖先，
    它会捕获所有未指定特定logger的日志消息

    level.upper()：
    将级别字符串转为大写

    getattr(logging, level.upper())：
    从logging模块获取对应的级别常量

    级别	值	含义
    DEBUG	10	最详细的调试信息
    INFO	20	确认程序按预期运行
    WARNING	30	表明一些意外情况，但程序仍能运行
    ERROR	40	由于严重问题，程序某些功能失败
    CRITICAL	50	严重错误，程序可能无法继续运行

    setLevel：设置logger的级别
    """
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, level.upper()))

    # 清楚现有的处理器
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # 控制台处理器
    """
    logging.StreamHandler：Python logging 模块中用于向流（如控制台）输出日志的处理器类
    sys.stdout：标准输出流，通常是终端/控制台
    整体作用：创建一个将日志消息发送到标准输出的处理器
    """
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件处理器（如果指定了日志文件）
    if log_file and log_dir:
        log_path = os.path.join(log_dir, log_file)
        os.makedirs(log_dir,exist_ok=True)

        file_handler = logging.FileHandler(log_path,encoding='utf-8')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)


