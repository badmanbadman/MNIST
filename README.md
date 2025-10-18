# MNIST手写数字识别项目

这是一个企业级的MNIST手写数字识别项目，展示了完整的深度学习项目架构。

## 项目结构
mnist-project/
├── configs/                 # 配置文件
│   ├── base.yaml
│   └── experiment_001.yaml
├── data/                    # 数据目录（自动创建）
├── src/                     # 源代码
│   ├── __init__.py
│   ├── data/               # 数据模块
│   │   ├── __init__.py
│   │   ├── data_loaders.py
│   │   └── transforms.py
│   ├── models/             # 模型模块
│   │   ├── __init__.py
│   │   ├── base_model.py
│   │   └── mnist_model.py
│   ├── training/           # 训练模块
│   │   ├── __init__.py
│   │   ├── base_trainer.py
│   │   ├── callbacks.py
│   │   └── metrics.py
│   ├── utils/              # 工具模块
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── logging.py
│   │   └── visualization.py
│   └── serving/            # 服务模块（扩展用）
│       ├── __init__.py
│       └── predictor.py
├── tests/                  # 测试
│   ├── __init__.py
│   ├── test_data.py
│   └── test_models.py
├── scripts/                # 可执行脚本
│   ├── train.py
│   ├── evaluate.py
│   └── serve.py
├── outputs/                # 输出目录
│   ├── models/            # 保存的模型
│   ├── logs/              # 训练日志
│   └── visualizations/    # 可视化结果
├── requirements.txt
├── setup.py
├── pyproject.toml
└── README.md


## 快速开始

### 安装依赖

pip install -r requirements.txt

### 训练模型
python scripts/train.py --config configs/base.yaml

### 评估模型
python scripts/evaluate.py --model outputs/models/best_model.pth

### 运行测试
pytest tests/

配置说明
项目使用YAML文件进行配置管理，主要配置包括：

数据配置

模型架构

训练参数

日志设置