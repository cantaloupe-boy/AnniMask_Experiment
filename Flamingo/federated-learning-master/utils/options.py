#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6
"""参数解析模块，定义了联邦学习训练过程中的各种参数"""

import argparse  # 导入argparse模块，用于解析命令行参数


def args_parser():
    """解析命令行参数
    
    Returns:
        argparse.Namespace: 包含所有参数的对象
    """
    # 创建参数解析器
    parser = argparse.ArgumentParser()
    # 联邦学习参数
    parser.add_argument('--epochs', type=int, default=3, help="训练轮次")  # 训练轮次，默认3
    parser.add_argument('--num_users', type=int, default=100, help="用户数量: K")  # 用户数量，默认100
    parser.add_argument('--frac', type=float, default=1, help="客户端比例: C")  # 客户端比例，默认1
    parser.add_argument('--local_ep', type=int, default=5, help="本地训练轮次: E")  # 本地训练轮次，默认5
    parser.add_argument('--local_bs', type=int, default=32, help="本地批次大小: B")  # 本地批次大小，默认32
    parser.add_argument('--bs', type=int, default=128, help="测试批次大小")  # 测试批次大小，默认128
    parser.add_argument('--lr', type=float, default=0.001, help="学习率")  # 学习率，默认0.001
    parser.add_argument('--momentum', type=float, default=0.5, help="SGD动量 (默认: 0.5)")  # SGD动量，默认0.5
    parser.add_argument('--split', type=str, default='user', help="训练-测试划分类型, user 或 sample")  # 数据划分类型，默认user

    # 模型参数
    parser.add_argument('--model', type=str, default='mlp', help='模型名称')  # 模型名称，默认mlp
    parser.add_argument('--kernel_num', type=int, default=9, help='每种卷积核的数量')  # 卷积核数量，默认9
    parser.add_argument('--kernel_sizes', type=str, default='3,4,5',
                        help='逗号分隔的卷积核尺寸')  # 卷积核尺寸，默认'3,4,5'
    parser.add_argument('--norm', type=str, default='batch_norm', help="标准化类型: batch_norm, layer_norm, 或 None")  # 标准化类型，默认batch_norm
    parser.add_argument('--num_filters', type=int, default=32, help="卷积层滤波器数量")  # 滤波器数量，默认32
    parser.add_argument('--max_pool', type=str, default='True',
                        help="是否使用最大池化而不是步长卷积")  # 最大池化选项，默认'True'

    # 其他参数
    parser.add_argument('--dataset', type=str, default='mnist', help="数据集名称")  # 数据集名称，默认'mnist'
    parser.add_argument('--iid', action='store_true', help='是否为独立同分布')  # IID设置标志
    parser.add_argument('--num_classes', type=int, default=10, help="类别数量")  # 类别数量，默认10
    parser.add_argument('--num_channels', type=int, default=3, help="图像通道数")  # 通道数，默认3
    parser.add_argument('--gpu', type=int, default=-1, help="GPU ID, -1 表示CPU")  # GPU ID，默认-1（CPU）
    parser.add_argument('--stopping_rounds', type=int, default=10, help='早停轮次')  # 早停轮次，默认10
    parser.add_argument('--verbose', action='store_true', help='详细输出')  # 详细输出标志
    parser.add_argument('--seed', type=int, default=1, help='随机种子 (默认: 1)')  # 随机种子，默认1
    parser.add_argument('--all_clients', action='store_true', help='对所有客户端进行聚合')  # 聚合所有客户端标志
    parser.add_argument('--dropout_rate', type=float, default=0, help='客户端掉线率 (默认: 0)')  # 客户端掉线率，默认0

    # Flamingo协议参数
    parser.add_argument('--num_decryptors', type=int, default=60, help='解密器数量')  # 解密器数量，默认60
    parser.add_argument('--threshold', type=int, default=5, help='门限解密阈值')  # 门限解密阈值，默认5
    parser.add_argument('--epsilon', type=float, default=0.02, help='图稀疏性参数')  # 图稀疏性参数，默认0.02
    parser.add_argument('--global_seed', type=int, default=12345, help='全局随机种子')  # 全局随机种子，默认12345
    parser.add_argument('--server_sk', type=int, default=123456, help='服务器私钥用于签名')  # 服务器私钥，默认123456
    
    # 并行处理参数
    parser.add_argument('--num_threads', type=int, default=0, help='并行训练的线程数 (0表示使用CPU核心数-2作为安全值)')  # 并行处理线程数，默认0（使用CPU核心数-2）
    parser.add_argument('--serial', action='store_true', help='使用串行处理而非并行处理 (默认: 使用并行)')  # 是否使用串行处理，默认False（即默认并行）

    parser.add_argument('--no_color', action='store_true', help='禁用彩色输出 (适用于非TTY环境)')  # 是否禁用颜色输出

    # 实验编号参数
    parser.add_argument('--exp_id', type=int, default=1,
                        help="实验序号，用于区分同一参数的多次实验")  # 实验序号，用于区分多次实验

    # 解析参数并返回
    args = parser.parse_args()
    
    # 设置并行处理标志：如果指定了--serial，则禁用并行；否则启用并行
    args.enable_parallel = not args.serial
    # 设置颜色输出标志
    args.use_color = not args.no_color
    
    # 如果num_threads为0，则设置为CPU核心数-2（保留一些给系统）
    if args.num_threads == 0:
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
        # 保留至少1个核心给系统，最多保留2个核心
        if cpu_count <= 4:
            # 如果CPU核心数较少，只保留1个核心给系统
            args.num_threads = max(1, cpu_count - 1)
        else:
            # 如果CPU核心数较多，保留2个核心给系统
            args.num_threads = max(1, cpu_count - 2)
    
    return args
