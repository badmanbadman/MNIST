from setuptools import setup, find_packages

setup(
    name='mnist-project',
    version='1.0.0',
    description='企业级MNIST手写数字识别项目'，
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "matplotlib>=3.5.0",
        "numpy>=1.21.0",
        "tensorboard>=2.12.0",
        "PyYAML>=6.0",
    ]
)