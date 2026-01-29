# main_fed.py
# !/usr/bin/env python
# -*- coding: utf-8 -*-
"""联邦学习主程序，实现Flamingo协议的完整训练流程"""

import copy  # 导入copy模块，用于深拷贝对象
import numpy as np  # 导入NumPy科学计算库
from torchvision import datasets, transforms  # 从torchvision导入数据集和变换
from torch.utils.data import DataLoader  # 导入DataLoader
import torch.nn.functional as F  # 导入F模块

import torch  # 导入PyTorch深度学习框架
import random  # 导入random随机数模块
import sys  # 导入sys系统模块
from concurrent.futures import ThreadPoolExecutor, as_completed  # 导入并发处理模块
import threading  # 导入线程模块
import pickle  # 导入pickle模块用于序列化
import datetime  # 导入datetime模块用于时间戳
import os  # 导入os模块

from utils.sampling import mnist_iid, mnist_noniid, cifar_iid  # 从utils.sampling导入采样函数
from utils.options import args_parser  # 从utils.options导入参数解析器
from models.Nets import MLP, CNNMnist, CNNCifar  # 从models.Nets导入神经网络模型

from client import Client, Decryptor  # 从client模块导入Client和Decryptor类
from server import Server  # 从server模块导入Server类
from crypto_utils import SCALING_FACTOR  # 从crypto_utils导入缩放因子
import datetime  # 导入datetime模块用于时间戳

# 定义颜色代码
COLORS = {
    'RED': '\033[31m',
    'GREEN': '\033[32m',
    'YELLOW': '\033[33m',
    'BLUE': '\033[34m',
    'MAGENTA': '\033[35m',
    'CYAN': '\033[36m',
    'WHITE': '\033[37m',
    'RESET': '\033[0m'  # 重置颜色
}

# 全局变量存储参数
global_args = None


def colored_print(message, color='WHITE', use_color=True):
    """
    输出带颜色的文字

    Args:
        message (str): 要输出的消息
        color (str): 颜色名称
        use_color (bool): 是否使用颜色
    """
    import sys
    import os

    # 如果有全局参数且设置了no_color，则禁用颜色
    if global_args is not None:
        use_color = global_args.use_color

    # 检测是否在终端中运行，以及是否支持颜色
    if use_color and os.name != 'nt' and sys.stdout.isatty():  # 非Windows且在终端中
        color_code = COLORS.get(color.upper(), '')
        reset_code = COLORS['RESET']
        if color.upper() == 'WHITE':
            # 白色直接输出，不需要特殊颜色码
            print(message)
        else:
            print(f"{color_code}{message}{reset_code}")
    elif os.name == 'nt':  # Windows系统
        # Windows系统上，如果使用了os.system('color')启用颜色支持
        os.system('color')  # 启用颜色支持
        color_code = COLORS.get(color.upper(), '')
        reset_code = COLORS['RESET']
        if color.upper() == 'WHITE':
            # 白色直接输出，不需要特殊颜色码
            print(message)
        else:
            print(f"{color_code}{message}{reset_code}")
    else:
        # 在没有TTY的环境中（如nohup、管道、重定向等），或用户明确禁用颜色，不使用颜色
        print(message)


def timestamp_log(message, color='WHITE', use_color=True):
    """
    输出带时间戳的日志信息

    Args:
        message (str): 日志消息
        color (str): 颜色名称
        use_color (bool): 是否使用颜色
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_message = f"[{timestamp}] {message}"
    colored_print(formatted_message, color, use_color)


def timestamp_success(message):
    """输出带时间戳的成功消息（绿色）"""
    timestamp_log(message, 'GREEN')


def timestamp_error(message):
    """输出带时间戳的错误消息（红色）"""
    timestamp_log(message, 'RED')


def timestamp_warning(message):
    """输出带时间戳的警告消息（黄色）"""
    timestamp_log(message, 'YELLOW')


def print_epoch_results(epoch, train_acc, train_loss, test_acc, test_loss):
    """
    打印每轮训练结果

    Args:
        epoch (int): 轮次
        train_acc (float): 训练准确率
        train_loss (float): 训练损失
        test_acc (float): 测试准确率
        test_loss (float): 测试损失
    """
    timestamp_success(f"第 {epoch + 1} 轮训练完成 - 训练准确率: {train_acc:.2f}%, 训练损失: {train_loss:.4f}, "
                      f"测试准确率: {test_acc:.2f}%, 测试损失: {test_loss:.4f}")


def print_epoch_failure(epoch, error_msg):
    """
    打印每轮训练失败信息

    Args:
        epoch (int): 轮次
        error_msg (str): 错误信息
    """
    timestamp_error(f"第 {epoch + 1} 轮训练失败 - {error_msg}")


def test_model(net_g, datatest, args):
    """
    测试模型性能

    Args:
        net_g: 网络模型
        datatest: 测试数据集
        args: 参数

    Returns:
        tuple: (accuracy, test_loss)
    """
    try:
        net_g.eval()
        # testing
        test_loss = 0
        correct = 0
        data_loader = DataLoader(datatest, batch_size=args.bs)
        l = len(data_loader)
        for idx, (data, target) in enumerate(data_loader):
            if args.gpu != -1:
                data, target = data.to(args.device), target.to(args.device)
            log_probs = net_g(data)
            # sum up batch loss
            test_loss += F.cross_entropy(log_probs, target, reduction='sum').item()
            # get the index of the max log-probability
            y_pred = log_probs.data.max(1, keepdim=True)[1]
            correct += y_pred.eq(target.data.view_as(y_pred)).long().cpu().sum()

        test_loss /= len(data_loader.dataset)
        accuracy = 100.00 * correct / len(data_loader.dataset)
        return accuracy, test_loss
    except Exception as e:
        timestamp_error(f"测试模型时发生错误: {str(e)}")
        raise


def calculate_training_metrics(net_g, dataset_train, dict_users, args):
    """
    计算训练指标

    Args:
        net_g: 网络模型
        dataset_train: 训练数据集
        dict_users: 用户数据分配
        args: 参数

    Returns:
        tuple: (train_accuracy, train_loss)
    """
    # 使用部分训练数据计算训练指标，避免计算量过大
    total_samples = 0
    correct_predictions = 0
    total_loss = 0

    # 随机选择一些用户来计算训练指标
    sampled_users = list(dict_users.keys())[:min(10, len(dict_users))]  # 最多选择10个用户

    # 从client模块导入DatasetSplit类
    from client import DatasetSplit

    for user_id in sampled_users:
        user_dataset = DatasetSplit(dataset_train, dict_users[user_id])
        data_loader = DataLoader(user_dataset, batch_size=args.bs, shuffle=False)

        for data, target in data_loader:
            data, target = data.to(args.device), target.to(args.device)
            net_g.eval()
            log_probs = net_g(data)
            loss = F.cross_entropy(log_probs, target, reduction='sum')

            total_loss += loss.item()
            total_samples += target.size(0)

            pred = log_probs.data.max(1, keepdim=True)[1]
            correct_predictions += pred.eq(target.data.view_as(pred)).long().cpu().sum().item()

    if total_samples == 0:
        timestamp_warning("训练指标计算: 没有可用样本")
        return 0.0, float('inf')

    train_accuracy = 100.0 * correct_predictions / total_samples
    train_loss = total_loss / total_samples

    timestamp_log(f"训练指标计算完成 - 准确率: {train_accuracy:.2f}%, 损失: {train_loss:.4f}")
    return train_accuracy, train_loss


def train_client_thread(client_id, global_weights, clients, iter, device):
    """
    用于在单独线程中训练客户端的函数

    Args:
        client_id: 客户端ID
        global_weights: 全局模型权重
        clients: 客户端字典
        iter: 当前轮次
        device: 计算设备

    Returns:
        tuple: (客户端ID, 训练后的权重, 损失值, 加密报告)
    """
    import torch
    import copy
    import numpy as np

    # 获取客户端
    client = clients[client_id]

    # 执行客户端本地训练，使用客户端的数据集引用
    w, loss = client.train_with_weights(global_weights, client.args, client.dataset_ref, client.idxs_ref)

    # 将模型参数转换为向量
    param_vec = client.parameters_to_vector(w)

    # 客户端生成加密报告
    report = client.generate_report(param_vec, iter)

    return client_id, w, loss, report


class ThreadSafeDict:
    """线程安全的字典，用于在多线程环境中安全地存储结果"""

    def __init__(self):
        self._dict = {}
        self._lock = threading.Lock()

    def __setitem__(self, key, value):
        with self._lock:
            self._dict[key] = value

    def __getitem__(self, key):
        with self._lock:
            return self._dict[key]

    def __contains__(self, key):
        with self._lock:
            return key in self._dict

    def keys(self):
        with self._lock:
            return list(self._dict.keys())

    def items(self):
        with self._lock:
            return list(self._dict.items())

    def values(self):
        with self._lock:
            return list(self._dict.values())


def print_setup_info(num_decryptors, threshold, epsilon):
    """
    输出设置阶段信息

    Args:
        num_decryptors (int): 解密器数量
        threshold (int): 解密阈值
        epsilon (float): 图稀疏性参数
    """
    timestamp_log(f"设置信息: 解密器数量={num_decryptors}, 解密阈值={threshold}, 图稀疏性参数={epsilon}")


def main():
    """主函数，执行联邦学习训练流程"""
    # 解析命令行参数
    args = args_parser()
    # 设置设备（GPU或CPU）
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

    # 设置全局参数
    global global_args
    global_args = args

    # 计算解密器数量L
    L = args.num_decryptors
    # 如果解密器数量小于4，打印警告
    if L < 4: timestamp_warning("警告: 解密器数量过小（推荐最小值为4）。")
    # 计算l值
    l = (L - 1) // 3
    # 计算计算出的阈值
    calculated_threshold = l + 1
    # 如果参数中没有阈值或阈值不符合要求，调整阈值
    if not hasattr(args, 'threshold') or args.threshold > L or args.threshold < calculated_threshold:
        timestamp_warning(f"调整阈值从 {getattr(args, 'threshold', 'None')} 到 {calculated_threshold}")
        args.threshold = calculated_threshold

    # 输出设置信息
    print_setup_info(args.num_decryptors, args.threshold, args.epsilon)

    # 如果数据集是MNIST
    if args.dataset == 'mnist':
        # 定义MNIST数据集的变换
        trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        # 加载MNIST训练数据集
        dataset_train = datasets.MNIST('../data/mnist/', train=True, download=True, transform=trans_mnist)
        # 加载MNIST测试数据集
        dataset_test = datasets.MNIST('../data/mnist/', train=False, download=True, transform=trans_mnist)
        # 根据IID设置选择数据分配方式
        if args.iid:
            dict_users = mnist_iid(dataset_train, args.num_users)
        else:
            dict_users = mnist_noniid(dataset_train, args.num_users)
    # 如果数据集是CIFAR
    elif args.dataset == 'cifar':
        # 定义CIFAR数据集的变换
        trans_cifar = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        # 加载CIFAR训练数据集
        dataset_train = datasets.CIFAR10('../data/cifar', train=True, download=True, transform=trans_cifar)
        # 加载CIFAR测试数据集
        dataset_test = datasets.CIFAR10('../data/cifar', train=False, download=True, transform=trans_cifar)
        # CIFAR只考虑IID设置
        if args.iid:
            dict_users = cifar_iid(dataset_train, args.num_users)
        else:
            # 非IID设置不支持CIFAR
            sys.exit('错误: CIFAR10只考虑IID设置')
    else:
        # 不支持的数据集
        sys.exit('错误: 不识别的数据集')

    # 获取图像尺寸
    img_size = dataset_train[0][0].shape
    # 根据模型和数据集类型创建全局网络
    if args.model == 'cnn' and args.dataset == 'cifar':
        net_glob = CNNCifar(args=args).to(args.device)
    elif args.model == 'cnn' and args.dataset == 'mnist':
        net_glob = CNNMnist(args=args).to(args.device)
    elif args.model == 'mlp':
        # 计算MLP输入维度
        len_in = 1
        for x in img_size: len_in *= x
        net_glob = MLP(dim_in=len_in, dim_hidden=200, dim_out=args.num_classes).to(args.device)
    else:
        # 不支持的模型
        sys.exit('错误: 不识别的模型')

    # 设置网络为训练模式
    net_glob.train()
    # 获取网络的初始参数状态字典
    w_glob = net_glob.state_dict()

    # [新增] 计算模型总参数数量，用于通信开销分析
    model_total_params = sum(p.numel() for p in net_glob.parameters())
    timestamp_log(f"模型总参数数量: {model_total_params}")

    # 打印初始化与设置阶段的标题
    timestamp_log("" + "=" * 50)
    timestamp_log("Flamingo协议: 初始化与设置阶段")
    timestamp_log("=" * 50)

    # 创建服务器实例
    server = Server(args, args.num_users)
    # 获取所有用户ID列表
    all_ids = list(range(args.num_users))
    # 随机选择解密器ID
    decryptor_ids = sorted([int(x) for x in np.random.choice(all_ids, args.num_decryptors, replace=False)])
    timestamp_log(f"选中的解密委员会ID: {decryptor_ids}")

    # 初始化客户端字典
    clients = {}
    timestamp_log("正在初始化客户端...")
    # 为每个用户创建客户端实例
    for i in range(args.num_users):
        if i in decryptor_ids:
            clients[i] = Decryptor(i, args, dataset_train, dict_users[i])
        else:
            clients[i] = Client(i, args, dataset_train, dict_users[i])
        # 向服务器注册客户端
        server.register_client(clients[i])

    timestamp_log("正在执行DKG设置...")
    # 执行服务器设置（包括DKG协议）
    server.setup(decryptor_ids, clients)

    # 检查全局公钥是否为空
    if server.PK is None: sys.exit("错误: 设置失败，全局公钥为空。")
    # 为每个客户端设置全局公钥
    for i in range(args.num_users):
        clients[i].args.PK = server.PK

    timestamp_log("正在建立客户端与解密者之间的对称密钥...")
    # 获取解密器公钥字典
    decryptor_pks = {d_id: d.pk for d_id, d in server.decryptors.items()}
    # 为每个客户端建立与解密器的对称密钥
    for i in range(args.num_users):
        clients[i].setup_symmetric_keys(decryptor_pks)

    # 打印训练循环阶段的标题
    timestamp_log("" + "=" * 50)
    timestamp_log("Flamingo协议: 开始训练循环")
    timestamp_log("=" * 50)

    # 初始化性能统计
    performance_stats_overall = {
        'compute_neighbors_time': [],
        'apply_individual_mask_time': [],
        'encrypt_individual_mask_time': [],
        'encrypt_pairwise_mask_time': [],
        'sign_pairwise_mask_time': [],
        'total_computation_time': []  # [新增]
    }

    # 存储每轮的性能统计数据
    rounds_performance_stats = []
    # 存储每轮解密者的性能统计数据
    rounds_decryptor_performance_stats = []

    # [新增] 初始化通信开销统计 (按轮次存储) - 客户端平均
    communication_stats_overall = {
        'masked_grad': [],  # 1. 梯度加掩码后的数据量
        'enc_self_seed': [],  # 2. 自掩码种子对称加密数据量
        'enc_pairwise_seed': [],  # 3. 成对掩码种子公钥加密数据量
        'agg_grad': [],  # 4. 收到聚合后梯度数据量
        'sign_pairwise': [],  # 5. 成对掩码种子密文签名数据量
        'total_comm': []  # 6. 总通信开销
    }

    # [新增] 初始化解密者通信开销统计 (按轮次存储) - 解密者平均
    decryptor_communication_stats_overall = {
        'comm_recv_req': [],
        'comm_send_recv_sig': [],
        'comm_send_decrypted': [],
        'comm_total': []
    }

    # [新增] 初始化服务器通信开销统计 (按轮次存储) - 服务器总和
    server_communication_stats_overall = {
        'rx_masked_grad': [],
        'rx_enc_seeds': [],
        'rx_signatures': [],
        'tx_agg_grad': [],
        'tx_requests': [],
        'rx_decrypted_shares': [],
        'total_comm': []
    }

    # [新增] 存储每轮协议总通信开销 (Server + All Clients + All Decryptors)
    protocol_total_comm = []

    # 初始化训练损失列表
    loss_train = []

    # [新增] 用于存储最后一轮的训练和测试指标
    final_train_acc = 0.0
    final_train_loss = 0.0
    final_test_acc = 0.0
    final_test_loss = 0.0

    # 开始训练循环，迭代指定轮次
    for iter in range(args.epochs):
        timestamp_log(f"--- 轮次 {iter + 1} ---")

        # 重置解密者的轮次统计
        for d in server.decryptors.values():
            d.reset_round_stats()

        # 初始化本地损失列表
        loss_locals = []
        # 计算选择的客户端数量
        m = max(int(args.frac * args.num_users), 1)
        # 服务器选择参与训练的客户端，排除解密者
        all_participating_ids = [i for i in range(args.num_users) if i not in decryptor_ids]
        # 从所有非解密者中选择参与训练的客户端（如果frac为1，则应该选择所有非解密者）
        if args.frac == 1.0:
            # 如果frac为1，选择所有非解密者进行训练
            selected_clients = all_participating_ids
        else:
            # 否则按原来的方式选择
            selected_participating = server.select_clients(iter, min(m, len(all_participating_ids)))
            selected_clients = [cid for cid in selected_participating if cid not in decryptor_ids]
        timestamp_log(
            f"服务器选择了 {len(selected_clients)} 个客户端进行训练（从 {len(all_participating_ids)} 个非解密者中选择，解密者不参与训练）。")

        # 生成图种子
        graph_seed = server.generate_graph_seed(iter)

        # 为选中的客户端确定邻居
        for cid in selected_clients:
            clients[cid].determine_neighbors(graph_seed, selected_clients)
            neighbor_ids = clients[cid].neighbors
            neighbor_pks = {nid: clients[nid].pk for nid in neighbor_ids}
            clients[cid].setup_pairwise_secrets(neighbor_pks)

        # 输出邻居统计信息
        neighbor_counts = [len(clients[cid].neighbors) for cid in selected_clients]
        avg_neighbors = sum(neighbor_counts) / len(neighbor_counts) if neighbor_counts else 0
        timestamp_log(f"本轮选择 {len(selected_clients)} 个客户端，平均邻居数: {avg_neighbors:.2f}")

        # 计算掉线率 - 分别在解密者和训练客户端中进行随机掉线
        dropout_rate = args.dropout_rate

        # 1. 解密者掉线处理
        num_decryptors_dropout = int(len(decryptor_ids) * dropout_rate)
        if num_decryptors_dropout > 0:
            dropout_decryptors = random.sample(decryptor_ids, num_decryptors_dropout)
        else:
            dropout_decryptors = []

        # 2. 训练客户端（非解密者）掉线处理
        # all_participating_ids 是所有非解密者（潜在训练客户端）的列表
        num_clients_dropout = int(len(all_participating_ids) * dropout_rate)
        if num_clients_dropout > 0:
            dropout_participating_candidates = random.sample(all_participating_ids, num_clients_dropout)
        else:
            dropout_participating_candidates = []

        # 3. 确定实际受影响的本轮选中客户端
        # 掉线候选者中，只有那些被选中参与本轮训练的客户端，才是有效的掉线训练客户端
        dropout_training_clients = [cid for cid in dropout_participating_candidates if cid in selected_clients]
        dropout_other_clients = [cid for cid in dropout_participating_candidates if cid not in selected_clients]

        # 总掉线候选名单（用于保持逻辑兼容性）
        dropout_candidates = dropout_decryptors + dropout_participating_candidates

        timestamp_log(
            f"【掉线分析】开始 - 掉线率: {dropout_rate}")
        timestamp_log(
            f"【掉线分析】解密者总数: {len(decryptor_ids)}, 计划掉线: {num_decryptors_dropout}, 实际掉线: {sorted([int(d) for d in dropout_decryptors])}")
        timestamp_log(
            f"【掉线分析】非解密者总数: {len(all_participating_ids)}, 计划掉线: {num_clients_dropout}")
        timestamp_log(
            f"【掉线分析】掉线候选中训练客户端: {sorted([int(c) for c in dropout_training_clients])} (共{len(dropout_training_clients)}个)")
        timestamp_log(
            f"【掉线分析】掉线候选中其他未选中客户端: {sorted([int(c) for c in dropout_other_clients])} (共{len(dropout_other_clients)}个)")

        # 所有选中的客户端都参与训练，但某些客户端的结果会因为掉线而不被使用
        all_training_clients = set(selected_clients)
        dropout_training_clients_set = set(dropout_training_clients)  # 掉线的训练客户端
        successful_training_clients = all_training_clients - dropout_training_clients_set  # 成功提交的训练客户端

        timestamp_log(
            f"【掉线结果】所有参与训练的客户端: {sorted([int(c) for c in all_training_clients])} (共{len(all_training_clients)}个)")
        timestamp_log(
            f"【掉线结果】因掉线未能提交结果的训练客户端: {sorted([int(c) for c in dropout_training_clients_set])} (共{len(dropout_training_clients_set)}个)")
        timestamp_log(
            f"【掉线结果】成功提交结果的训练客户端: {sorted([int(c) for c in successful_training_clients])} (共{len(successful_training_clients)}个)")
        timestamp_log(
            f"【掉线结果】有效参与聚合的客户端占比: {len(successful_training_clients)}/{len(all_training_clients)} = {len(successful_training_clients) / len(all_training_clients) * 100:.2f}%")

        if len(dropout_training_clients_set) > 0:
            dropout_list = [int(client_id) for client_id in sorted(list(dropout_training_clients_set))]
            timestamp_log(f"【掉线详情】本轮掉线未能提交的训练客户端列表: {dropout_list}")

        # 输出总体统计
        effective_dropout_rate = len(dropout_training_clients_set) / len(all_training_clients) if len(
            all_training_clients) > 0 else 0
        timestamp_log(
            f"【掉线统计】有效掉线数: {len(dropout_training_clients_set)}, 有效掉线率: {effective_dropout_rate:.2%} (基于参与训练的客户端)")

        # 初始化报告字典和本地参数模板
        reports = {}
        w_locals_template = None

        # 所有选中的客户端都开始训练
        all_actual_clients = all_training_clients  # 所有选中的客户端都参与训练

        # 使用并行处理训练客户端
        if args.enable_parallel:
            timestamp_log(
                f"开始并行训练 {len(all_actual_clients)} 个选中客户端，使用 {args.num_threads} 个线程 (基于CPU核心数的安全配置)...")

            # 准备全局模型权重
            global_weights = copy.deepcopy(net_glob.state_dict())

            # 使用ThreadPoolExecutor进行并行处理，限制最大工作线程数不超过客户端数量和可用线程数的较小值
            max_workers = min(len(all_actual_clients), args.num_threads)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # 提交所有客户端训练任务
                futures = {
                    executor.submit(
                        train_client_thread,
                        cid,
                        global_weights,
                        clients,
                        iter,
                        args.device
                    ): cid for cid in all_actual_clients
                }

                # 收集结果
                for future in as_completed(futures):
                    try:
                        cid, w, loss, report = future.result()

                        # 检查此客户端是否因掉线而不提交结果
                        if cid in dropout_training_clients_set:
                            timestamp_log(
                                f"轮次 {iter + 1}: 客户端 {cid + 1} 训练完成但因掉线未提交结果，邻居数: {len(clients[cid].neighbors)}, 损失: {loss:.4f}")
                            continue  # 不将此客户端的报告添加到reports中

                        # 将损失添加到本地损失列表
                        loss_locals.append(loss)
                        # 如果本地参数模板为空，设置为当前参数
                        if w_locals_template is None: w_locals_template = w
                        # 添加报告到报告字典
                        reports[cid] = report

                        # 输出客户端训练完成信息
                        timestamp_log(
                            f"轮次 {iter + 1}: 客户端 {cid + 1} 训练完成并提交，邻居数: {len(clients[cid].neighbors)}, 损失: {loss:.4f}")

                    except Exception as e:
                        cid = futures[future]
                        timestamp_error(f"客户端 {cid} 训练时出错: {e}")
                        raise
        else:
            # 串行处理
            timestamp_log(f"开始串行训练 {len(all_actual_clients)} 个选中客户端...")

            # 准备全局模型权重
            global_weights = copy.deepcopy(net_glob.state_dict())

            for cid in all_actual_clients:
                try:
                    cid, w, loss, report = train_client_thread(
                        cid,
                        global_weights,
                        clients,
                        iter,
                        args.device
                    )

                    # 检查此客户端是否因掉线而不提交结果
                    if cid in dropout_training_clients_set:
                        timestamp_log(
                            f"轮次 {iter + 1}: 客户端 {cid + 1} 训练完成但因掉线未提交结果，邻居数: {len(clients[cid].neighbors)}, 损失: {loss:.4f}")
                        continue  # 不将此客户端的报告添加到reports中

                    # 将损失添加到本地损失列表
                    loss_locals.append(loss)
                    # 如果本地参数模板为空，设置为当前参数
                    if w_locals_template is None: w_locals_template = w
                    # 添加报告到报告字典
                    reports[cid] = report

                    # 输出客户端训练完成信息
                    timestamp_log(
                        f"轮次 {iter + 1}: 客户端 {cid + 1} 训练完成并提交，邻居数: {len(clients[cid].neighbors)}, 损失: {loss:.4f}")

                except Exception as e:
                    timestamp_error(f"客户端 {cid} 训练时出错: {e}")
                    raise
        # 传入当前轮次 iter
        # 服务器聚合客户端报告
        masked_sum, online_clients_list = server.aggregate_reports(reports, iter)
        # 如果聚合失败或没有在线客户端，继续下一轮
        if masked_sum is None or len(online_clients_list) == 0:
            continue

        timestamp_log("正在执行安全重构...")
        try:
            # 服务器执行交叉检查和重构
            # 传入掉线的解密者列表，使服务器知道哪些解密者不在线
            mask_correction = server.cross_check_and_reconstruct(reports, selected_clients, graph_seed,
                                                                 dropout_decryptors)  # 传递掉线的解密者
            # 如果重构失败，继续下一轮
            if mask_correction is None: continue
        except Exception as e:
            timestamp_error(f"重构过程中出现异常: {e}")
            continue

        # [修改] 使用封装在 server 中的方法来执行反量化和模型更新，并统计时间
        server.compute_unmask_and_update_model(masked_sum, mask_correction, online_clients_list, w_locals_template,
                                               net_glob, w_glob)

        # 计算平均损失
        loss_avg = sum(loss_locals) / len(loss_locals) if loss_locals else 0

        # 计算训练和测试指标
        try:
            # 计算训练指标
            train_acc, train_loss = calculate_training_metrics(net_glob, dataset_train, dict_users, args)
            # 计算测试指标
            test_acc, test_loss = test_model(net_glob, dataset_test, args)

            # [新增] 更新最后一轮的指标，用于文件输出
            final_train_acc = train_acc.item() if hasattr(train_acc, 'item') else train_acc
            final_train_loss = train_loss
            final_test_acc = test_acc.item() if hasattr(test_acc, 'item') else test_acc
            final_test_loss = test_loss

            # 打印每轮结果
            print_epoch_results(iter, final_train_acc, final_train_loss, final_test_acc, final_test_loss)

        except Exception as e:
            print_epoch_failure(iter, f"计算训练/测试指标时出错: {e}")

        # 将平均损失添加到训练损失列表
        loss_train.append(loss_avg)

        # 收集本轮的客户端性能统计数据
        round_stats = {
            'compute_neighbors_time': [],
            'apply_individual_mask_time': [],
            'encrypt_individual_mask_time': [],
            'encrypt_pairwise_mask_time': [],
            'sign_pairwise_mask_time': [],
            'total_computation_time': []  # [新增]
        }

        # [新增] 收集本轮通信开销 (针对成功参与训练的客户端)
        round_comm_stats = {
            'masked_grad': [],
            'enc_self_seed': [],
            'enc_pairwise_seed': [],
            'agg_grad': [],
            'sign_pairwise': [],
            'total_comm': []
        }

        for client_id in successful_training_clients:  # 只统计成功参与训练的客户端
            if client_id in clients:
                client = clients[client_id]
                # 收集每个客户端的平均时间
                for stat_name in round_stats.keys():
                    times = client.performance_stats[stat_name]
                    if times:
                        # 计算该客户端此项操作的平均时间
                        avg_time_for_client = sum(times) / len(times) if len(times) > 0 else 0
                        round_stats[stat_name].append(avg_time_for_client)

                # [新增] 计算该客户端的通信开销
                # 1. Masked Gradients: 64-bit int (8 bytes) per param
                s_masked_grad = model_total_params * 8

                # 2. Encrypted Self-Mask Seed: AES-GCM (Seed 32B + Nonce 12B + Tag 16B = 60B)
                s_enc_self_seed = 60

                # 3. Encrypted Pairwise Mask Seeds: ElGamal P-256 (2 * 65B Compressed Point = 130B per neighbor)
                # 客户端发给服务器转发给邻居
                num_neighbors = len(client.neighbors)
                s_enc_pairwise_seed = num_neighbors * 130

                # 4. Aggregated Gradients received: Float32 (4 bytes) per param
                s_agg_grad = model_total_params * 4

                # 5. Signature of Pairwise Mask Seed Ciphertext: ECDSA P-256 (Avg 72B)
                # 假设对每个发给邻居的密文包进行签名
                s_sign_pairwise = num_neighbors * 72

                # 6. Total
                s_total = s_masked_grad + s_enc_self_seed + s_enc_pairwise_seed + s_agg_grad + s_sign_pairwise

                # 存储该客户端的统计数据
                round_comm_stats['masked_grad'].append(s_masked_grad)
                round_comm_stats['enc_self_seed'].append(s_enc_self_seed)
                round_comm_stats['enc_pairwise_seed'].append(s_enc_pairwise_seed)
                round_comm_stats['agg_grad'].append(s_agg_grad)
                round_comm_stats['sign_pairwise'].append(s_sign_pairwise)
                round_comm_stats['total_comm'].append(s_total)

        # 将本轮统计添加到总统计中
        rounds_performance_stats.append(round_stats)

        # [新增] 将本轮通信统计的平均值添加到总统计中
        for k, v in round_comm_stats.items():
            if v:
                avg_round_val = sum(v) / len(v)
                communication_stats_overall[k].append(avg_round_val)

        # 收集本轮的解密者性能统计数据
        round_decryptor_stats = {
            'sign_verify_req_time': [],
            'decrypt_individual_share_time': [],
            'decrypt_pairwise_seed_time': [],
            'total_computation_time': []  # [新增]
        }

        # [新增] 收集本轮解密者通信开销
        round_decryptor_comm_stats = {
            'comm_recv_req': [],
            'comm_send_recv_sig': [],
            'comm_send_decrypted': [],
            'comm_total': []
        }

        # [新增] 在收集解密者统计前，先让解密者计算本轮总时间
        for decryptor in server.decryptors.values():
            decryptor.finalize_round_stats()

        # 统计在线解密者的数据
        # 注意：需要排除掉线的解密者
        online_decryptor_ids = [d_id for d_id in decryptor_ids if d_id not in dropout_decryptors]

        for d_id in online_decryptor_ids:
            decryptor = server.decryptors[d_id]

            # 计算开销统计
            for stat_name in round_decryptor_stats.keys():
                times = decryptor.decryptor_perf_stats[stat_name]
                if times:
                    # 计算该解密者此项操作的平均时间
                    avg_time = sum(times) / len(times) if len(times) > 0 else 0
                    round_decryptor_stats[stat_name].append(avg_time)

            # [新增] 通信开销统计
            for stat_name in round_decryptor_comm_stats.keys():
                vals = decryptor.decryptor_perf_stats[stat_name]
                if vals:
                    # 同样取最后一个值（本轮的）
                    val = vals[-1]
                    round_decryptor_comm_stats[stat_name].append(val)

        rounds_decryptor_performance_stats.append(round_decryptor_stats)

        # [新增] 将本轮解密者通信统计的平均值添加到总统计中
        for k, v in round_decryptor_comm_stats.items():
            if v:
                avg_round_val = sum(v) / len(v)
                decryptor_communication_stats_overall[k].append(avg_round_val)

        # [新增] 计算服务器本轮通信开销 (Server Perspective)
        # 服务器的接收/发送量是基于所有在线客户端/解密者的数据量总和

        # 1. Server RX Masked Gradients = Sum of all online clients' masked gradient upload
        server_rx_masked = sum(round_comm_stats['masked_grad'])
        server_communication_stats_overall['rx_masked_grad'].append(server_rx_masked)

        # 2. Server RX Encrypted Seeds = Sum of all online clients' (enc_self + enc_pairwise)
        # 列表相加需要使用 zip
        server_rx_seeds = sum([x + y for x, y in zip(round_comm_stats['enc_self_seed'],
                                                     round_comm_stats['enc_pairwise_seed'])]) if round_comm_stats[
            'enc_self_seed'] else 0
        server_communication_stats_overall['rx_enc_seeds'].append(server_rx_seeds)

        # 3. Server RX Signatures = Sum of all online clients' pairwise signatures
        server_rx_sigs = sum(round_comm_stats['sign_pairwise'])
        server_communication_stats_overall['rx_signatures'].append(server_rx_sigs)

        # 4. Server TX Aggregated Gradients = Sum of all online clients' download of agg grad
        server_tx_agg = sum(round_comm_stats['agg_grad'])
        server_communication_stats_overall['tx_agg_grad'].append(server_tx_agg)

        # 5. Server TX Requests = Sum of all online decryptors' received req size
        server_tx_req = sum(round_decryptor_comm_stats['comm_recv_req'])
        server_communication_stats_overall['tx_requests'].append(server_tx_req)

        # 6. Server RX Decrypted Shares = Sum of all online decryptors' decrypted shares sent
        server_rx_dec = sum(round_decryptor_comm_stats['comm_send_decrypted'])
        server_communication_stats_overall['rx_decrypted_shares'].append(server_rx_dec)

        # 7. Total Server Communication
        server_total = (server_rx_masked + server_rx_seeds + server_rx_sigs +
                        server_tx_agg + server_tx_req + server_rx_dec)
        server_communication_stats_overall['total_comm'].append(server_total)

        # [新增] 计算本轮协议运行总通信开销 (All Clients + All Decryptors + Server)
        # Client Total for this round:
        client_round_total = sum(round_comm_stats['total_comm'])
        # Decryptor Total for this round:
        decryptor_round_total = sum(round_decryptor_comm_stats['comm_total'])
        # Server Total for this round is already calculated as server_total

        protocol_round_total = client_round_total + decryptor_round_total + server_total
        protocol_total_comm.append(protocol_round_total)



    # 计算并输出性能分析结果
    timestamp_log("=" * 50)
    timestamp_log("性能分析结果 (单位: 毫秒)")
    timestamp_log("=" * 50)

    # 定义变量用于存储三个角色的总计算开销
    avg_client_total_time_ms = 0.0
    avg_decryptor_total_time_ms = 0.0
    avg_server_total_time_ms = 0.0

    # 计算客户端跨轮平均性能
    timestamp_log(">> 客户端计算开销统计:")
    for stat_name in ['compute_neighbors_time', 'apply_individual_mask_time',
                      'encrypt_individual_mask_time', 'encrypt_pairwise_mask_time',
                      'sign_pairwise_mask_time', 'total_computation_time']:
        all_round_averages = []
        for round_stat in rounds_performance_stats:
            if round_stat[stat_name]:  # 如果该轮有数据
                # 计算该轮的平均时间（对参与该轮训练的客户端求平均）
                round_avg = sum(round_stat[stat_name]) / len(round_stat[stat_name])
                all_round_averages.append(round_avg)

        if all_round_averages:
            # 计算所有轮次的平均时间
            overall_avg_time = sum(all_round_averages) / len(all_round_averages)
            avg_time_ms = overall_avg_time * 1000  # 转换为毫秒
            timestamp_log(f"  {stat_name.replace('_', ' ').title()}: {avg_time_ms:.6f} ms")

            # [新增] 捕获客户端总计算开销
            if stat_name == 'total_computation_time':
                avg_client_total_time_ms = avg_time_ms
        else:
            timestamp_log(f"  {stat_name.replace('_', ' ').title()}: 无数据")

    # 计算解密者跨轮平均性能
    timestamp_log(">> 解密者计算开销统计:")
    for stat_name in ['sign_verify_req_time', 'decrypt_individual_share_time',
                      'decrypt_pairwise_seed_time', 'total_computation_time']:
        all_round_averages = []
        for round_stat in rounds_decryptor_performance_stats:
            if round_stat[stat_name]:
                # 计算该轮的平均时间
                round_avg = sum(round_stat[stat_name]) / len(round_stat[stat_name])
                all_round_averages.append(round_avg)

        if all_round_averages:
            overall_avg_time = sum(all_round_averages) / len(all_round_averages)
            avg_time_ms = overall_avg_time * 1000
            timestamp_log(f"  {stat_name.replace('_', ' ').title()}: {avg_time_ms:.6f} ms")

            # [新增] 捕获解密者总计算开销
            if stat_name == 'total_computation_time':
                avg_decryptor_total_time_ms = avg_time_ms
        else:
            timestamp_log(f"  {stat_name.replace('_', ' ').title()}: 无数据")

    # [新增] 计算服务器跨轮平均性能
    timestamp_log(">> 服务器计算开销统计:")
    server_stat_keys = ['aggregate_time', 'construct_req_time', 'reconstruct_individual_seed_time',
                        'decrypt_pairwise_seed_time', 'compute_individual_mask_time',
                        'compute_pairwise_mask_time', 'unmask_aggregate_time',  # 加入这一项
                        'total_computation_time']

    for stat_name in server_stat_keys:
        # server.server_perf_stats[stat_name] 是一个列表，存储了每轮的总时间
        times = server.server_perf_stats[stat_name]
        if times:
            # 计算多轮平均值
            avg_time = sum(times) / len(times)
            avg_time_ms = avg_time * 1000
            timestamp_log(f"  {stat_name.replace('_', ' ').title()}: {avg_time_ms:.6f} ms")

            # [新增] 捕获服务器总计算开销
            if stat_name == 'total_computation_time':
                avg_server_total_time_ms = avg_time_ms
        else:
            timestamp_log(f"  {stat_name.replace('_', ' ').title()}: 无数据")

    # [新增] 协议运行总计算开销统计
    timestamp_log(">> 协议运行总计算开销统计:")
    total_protocol_cost_ms = avg_client_total_time_ms + avg_decryptor_total_time_ms + avg_server_total_time_ms
    timestamp_log(f"  Total Protocol Computation Cost: {total_protocol_cost_ms:.6f} ms")
    timestamp_log(
        f"  (公式: 客户端单轮总开销({avg_client_total_time_ms:.2f}) + 解密者单轮总开销({avg_decryptor_total_time_ms:.2f}) + 服务器单轮总开销({avg_server_total_time_ms:.2f}))")

    # [新增] 通信开销分析 (统一样式)
    timestamp_log("=" * 50)
    timestamp_log("通信开销分析 (单位: Bytes)")
    timestamp_log("=" * 50)

    # 1. 客户端
    timestamp_log(">> 客户端通信开销统计 (单个在线客户端单轮平均):")
    comm_display_names = {
        'masked_grad': 'Masked Gradients Upload (Int64)',
        'enc_self_seed': 'Encrypted Self-Mask Seed (AES-GCM)',
        'enc_pairwise_seed': 'Encrypted Pairwise Seeds (ElGamal)',
        'agg_grad': 'Aggregated Gradients Download (Float32)',
        'sign_pairwise': 'Pairwise Seed Signatures (ECDSA)',
        'total_comm': 'Total Communication Cost'
    }

    for key, display_name in comm_display_names.items():
        vals = communication_stats_overall[key]
        if vals:
            avg_val = sum(vals) / len(vals)
            timestamp_log(f"  {display_name}: {avg_val:.2f} bytes")
        else:
            timestamp_log(f"  {display_name}: 无数据")

    # 2. 解密者
    timestamp_log(">> 解密者通信开销统计 (单个在线解密者单轮平均):")
    decryptor_comm_display_names = {
        'comm_recv_req': 'Received Reconstruction Requests',
        'comm_send_recv_sig': 'Signatures Exchanged (Sent + Recv)',
        'comm_send_decrypted': 'Decrypted Shares Sent (Individual + Pairwise)',
        'comm_total': 'Total Communication Cost'
    }

    for key, display_name in decryptor_comm_display_names.items():
        vals = decryptor_communication_stats_overall[key]
        if vals:
            avg_val = sum(vals) / len(vals)
            timestamp_log(f"  {display_name}: {avg_val:.2f} bytes")
        else:
            timestamp_log(f"  {display_name}: 无数据")

    # 3. 服务器
    timestamp_log(">> 服务器通信开销统计 (单轮平均):")
    server_comm_display_names = {
        'rx_masked_grad': 'Server RX Masked Gradients',
        'rx_enc_seeds': 'Server RX Encrypted Seeds',
        'rx_signatures': 'Server RX Signatures',
        'tx_agg_grad': 'Server TX Aggregated Gradients',
        'tx_requests': 'Server TX Requests',
        'rx_decrypted_shares': 'Server RX Decrypted Shares',
        'total_comm': 'Total Communication Cost'
    }

    for key, display_name in server_comm_display_names.items():
        vals = server_communication_stats_overall[key]
        if vals:
            # 每轮求出单轮总和(已经存在vals里了)，再取平均
            avg_val = sum(vals) / len(vals)
            timestamp_log(f"  {display_name}: {avg_val:.2f} bytes")
        else:
            timestamp_log(f"  {display_name}: 无数据")

    # [新增] 4. 协议总通信开销
    timestamp_log(">> 协议运行总通信开销统计:")
    if protocol_total_comm:
        avg_protocol_comm = sum(protocol_total_comm) / len(protocol_total_comm)
        timestamp_log(f"  Total Protocol Communication Cost: {avg_protocol_comm:.2f} bytes")
        timestamp_log(f"  (公式: 所有在线客户端单轮通信开销之和 + 所有在线解密者单轮通信开销之和 + 服务器单轮通信开销)")
    else:
        avg_protocol_comm = 0.0
        timestamp_log("  Total Protocol Communication Cost: 无数据")

    # 输出每种操作的详细统计（客户端）
    timestamp_log("\n详细性能统计 (客户端, 单位: 毫秒):")
    for stat_name in ['compute_neighbors_time', 'apply_individual_mask_time',
                      'encrypt_individual_mask_time', 'encrypt_pairwise_mask_time',
                      'sign_pairwise_mask_time', 'total_computation_time']:
        all_round_averages = []
        for round_stat in rounds_performance_stats:
            if round_stat[stat_name]:  # 如果该轮有数据
                # 计算该轮的平均时间（对参与该轮训练的客户端求平均）
                round_avg = sum(round_stat[stat_name]) / len(round_stat[stat_name])
                all_round_averages.append(round_avg)

        if all_round_averages:
            # 计算所有轮次的平均时间
            overall_avg_time = sum(all_round_averages) / len(all_round_averages)
            avg_time_ms = overall_avg_time * 1000  # 转换为毫秒
            total_time_ms = sum(all_round_averages) * 1000  # 所有轮次的总时间
            count = len(all_round_averages)  # 轮次数量
            timestamp_log(
                f"  {stat_name.replace('_', ' ').title()}: 平均 {avg_time_ms:.6f} ms, 总计 {total_time_ms:.6f} ms, 轮次数 {count}")
        else:
            timestamp_log(f"  {stat_name.replace('_', ' ').title()}: 无数据")

    # 输出每种操作的详细统计（解密者）
    timestamp_log("\n详细性能统计 (解密者, 单位: 毫秒):")
    for stat_name in ['sign_verify_req_time', 'decrypt_individual_share_time',
                      'decrypt_pairwise_seed_time', 'total_computation_time']:
        all_round_averages = []
        for round_stat in rounds_decryptor_performance_stats:
            if round_stat[stat_name]:
                round_avg = sum(round_stat[stat_name]) / len(round_stat[stat_name])
                all_round_averages.append(round_avg)

        if all_round_averages:
            overall_avg_time = sum(all_round_averages) / len(all_round_averages)
            avg_time_ms = overall_avg_time * 1000
            total_time_ms = sum(all_round_averages) * 1000
            count = len(all_round_averages)
            timestamp_log(
                f"  {stat_name.replace('_', ' ').title()}: 平均 {avg_time_ms:.6f} ms, 总计 {total_time_ms:.6f} ms, 轮次数 {count}")
        else:
            timestamp_log(f"  {stat_name.replace('_', ' ').title()}: 无数据")

    # [新增] 输出每种操作的详细统计（服务器）
    timestamp_log("\n详细性能统计 (服务器, 单位: 毫秒):")
    for stat_name in server_stat_keys:
        times = server.server_perf_stats[stat_name]
        if times:
            avg_time = sum(times) / len(times)
            avg_time_ms = avg_time * 1000
            total_time_ms = sum(times) * 1000
            count = len(times)
            timestamp_log(
                f"  {stat_name.replace('_', ' ').title()}: 平均 {avg_time_ms:.6f} ms, 总计 {total_time_ms:.6f} ms, 轮次数 {count}")
        else:
            timestamp_log(f"  {stat_name.replace('_', ' ').title()}: 无数据")

    # [新增] 将统计结果写入文件
    try:
        # 1. 准备数据
        # 客户端计算开销 (平均)
        client_comp = {}
        for stat_name in ['compute_neighbors_time', 'apply_individual_mask_time',
                          'encrypt_individual_mask_time', 'encrypt_pairwise_mask_time',
                          'sign_pairwise_mask_time', 'total_computation_time']:
            all_round_averages = []
            for round_stat in rounds_performance_stats:
                if round_stat[stat_name]:
                    round_avg = sum(round_stat[stat_name]) / len(round_stat[stat_name])
                    all_round_averages.append(round_avg)
            client_comp[stat_name] = (
                        sum(all_round_averages) / len(all_round_averages) * 1000) if all_round_averages else 0.0

        # 解密者计算开销 (平均)
        decryptor_comp = {}
        for stat_name in ['sign_verify_req_time', 'decrypt_individual_share_time',
                          'decrypt_pairwise_seed_time', 'total_computation_time']:
            all_round_averages = []
            for round_stat in rounds_decryptor_performance_stats:
                if round_stat[stat_name]:
                    round_avg = sum(round_stat[stat_name]) / len(round_stat[stat_name])
                    all_round_averages.append(round_avg)
            decryptor_comp[stat_name] = (
                        sum(all_round_averages) / len(all_round_averages) * 1000) if all_round_averages else 0.0

        # 服务器计算开销 (平均)
        server_comp = {}
        for stat_name in server_stat_keys:
            times = server.server_perf_stats[stat_name]
            server_comp[stat_name] = (sum(times) / len(times) * 1000) if times else 0.0

        # 通信开销 (平均)
        client_comm = {}
        for k in communication_stats_overall:
            vals = communication_stats_overall[k]
            client_comm[k] = (sum(vals) / len(vals)) if vals else 0.0

        decryptor_comm = {}
        for k in decryptor_communication_stats_overall:
            vals = decryptor_communication_stats_overall[k]
            decryptor_comm[k] = (sum(vals) / len(vals)) if vals else 0.0

        server_comm = {}
        for k in server_communication_stats_overall:
            vals = server_communication_stats_overall[k]
            server_comm[k] = (sum(vals) / len(vals)) if vals else 0.0

        # 2. 构建内容字符串
        file_content = f"""=== 联邦学习安全聚合协议开销统计 ===

【1.单个客户端计算开销】
计算邻居计算开销: {client_comp.get('compute_neighbors_time', 0):.6f} ms
添加掩码计算开销: {client_comp.get('apply_individual_mask_time', 0):.6f} ms
自掩码种子加密计算开销: {client_comp.get('encrypt_individual_mask_time', 0):.6f} ms
成对掩码种子加密计算开销: {client_comp.get('encrypt_pairwise_mask_time', 0):.6f} ms
签名成对掩码种子计算开销: {client_comp.get('sign_pairwise_mask_time', 0):.6f} ms
单个客户端总计算开销: {client_comp.get('total_computation_time', 0):.6f} ms

【2.单个解密者计算开销】
对req签名和验证计算开销:{decryptor_comp.get('sign_verify_req_time', 0):.6f} ms
解密自掩码密文计算开销:{decryptor_comp.get('decrypt_individual_share_time', 0):.6f} ms
解密成对掩码密文计算开销:{decryptor_comp.get('decrypt_pairwise_seed_time', 0):.6f} ms
单个解密者总计算开销：{decryptor_comp.get('total_computation_time', 0):.6f} ms

【3.单个服务器计算开销】
聚合掩码后的梯度计算开销:{server_comp.get('aggregate_time', 0):.6f} ms
构造req请求计算开销:{server_comp.get('construct_req_time', 0):.6f} ms
恢复自掩码种子计算开销:{server_comp.get('reconstruct_individual_seed_time', 0):.6f} ms
解密成对掩码种子计算开销：{server_comp.get('decrypt_pairwise_seed_time', 0):.6f} ms
计算自掩码（PRG）计算开销：{server_comp.get('compute_individual_mask_time', 0):.6f} ms
计算成对掩码（PRG）计算开销：{server_comp.get('compute_pairwise_mask_time', 0):.6f} ms
聚合去掩码后梯度计算开销：{server_comp.get('unmask_aggregate_time', 0):.6f} ms
服务器总计算开销:{server_comp.get('total_computation_time', 0):.6f} ms

【4.协议运行计算开销】
总计算开销:{total_protocol_cost_ms:.6f} ms

【5.单个客户端通信开销】
梯度加掩码后数据量:{client_comm.get('masked_grad', 0):.2f} Bytes
加密自掩码种子数据量:{client_comm.get('enc_self_seed', 0):.2f} Bytes
加密成对掩码种子数据量:{client_comm.get('enc_pairwise_seed', 0):.2f} Bytes
接受聚合后的梯度数据量:{client_comm.get('agg_grad', 0):.2f} Bytes
成对掩码种子签名数据量:{client_comm.get('sign_pairwise', 0):.2f} Bytes
单个客户端总通信开销:{client_comm.get('total_comm', 0):.2f} Bytes

【6.单个解密者通信开销】
接收服务器req请求数据量:{decryptor_comm.get('comm_recv_req', 0):.2f} Bytes
对其他解密者收发签名数据量:{decryptor_comm.get('comm_send_recv_sig', 0):.2f} Bytes
发送给服务器解密后的自掩码与成对掩码数据量:{decryptor_comm.get('comm_send_decrypted', 0):.2f} Bytes
单个解密者总通信开销:{decryptor_comm.get('comm_total', 0):.2f} Bytes

【7.单个服务器通信开销】
接收所有客户端加掩码后的梯度总和数据量:{server_comm.get('rx_masked_grad', 0):.2f} Bytes
接收所有客户端掩码种子密文总和数据量:{server_comm.get('rx_enc_seeds', 0):.2f} Bytes
接受所有客户端对成对掩码种子签名总和数据量:{server_comm.get('rx_signatures', 0):.2f} Bytes
发送给所有客户端聚合的梯度数据量:{server_comm.get('tx_agg_grad', 0):.2f} Bytes
发送给所有解密者req请求的数据量：{server_comm.get('tx_requests', 0):.2f} Bytes
接受所有解密者发送的解密后的自掩码与成对掩码数据量：{server_comm.get('rx_decrypted_shares', 0):.2f} Bytes
服务器总通信开销数据量:{server_comm.get('total_comm', 0):.2f} Bytes

【8.协议运行通信开销】
总通信开销:{avg_protocol_comm:.2f} Bytes

【9.准确率与损失值测试结果】
训练准确率:{final_train_acc:.2f}%
训练损失值:{final_train_loss:.4f}
测试准确率:{final_test_acc:.2f}%
测试损失值:{final_test_loss:.4f}

【10.实验配置】
本地训练轮数: {args.local_ep}
本地批量大小: {args.local_bs}
学习率: {args.lr}
SGD动量:{args.momentum}
客户端数量: {args.num_users - args.num_decryptors}
掉线率:{args.dropout_rate}
总训练轮数: {args.epochs}
"""
        # 确保save目录存在
        os.makedirs('./save', exist_ok=True)
        
        # 3. 写入文件
        filename = f"./save/fed_{args.model}_{args.dataset}_{args.dropout_rate}_{args.num_users - args.num_decryptors}_{args.epochs}_{args.exp_id}.txt"
        with open(filename, "w", encoding='utf-8') as f:
            f.write(file_content)

        timestamp_log(f"统计结果已保存到文件: {filename}")

    except Exception as e:
        timestamp_error(f"保存统计文件时出错: {e}")


if __name__ == '__main__':
    main()