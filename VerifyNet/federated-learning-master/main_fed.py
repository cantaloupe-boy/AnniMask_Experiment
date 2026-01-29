import argparse
import torch
import numpy as np
from py_ecc.fields import FQ2, FQ12, FQ
from torch import nn
from torchvision import datasets, transforms
from models.Nets import MLP, CNNMnist, CNNCifar
from utils.options import args_parser
from utils.sampling import mnist_iid, mnist_noniid, cifar_iid
from models.test import test_img
import time
import copy
import random
import os
from typing import Dict, List, Set, Tuple
from utils.client import FLClient
from utils.server import FLServer
from utils.TrustedAuthority import TrustedAuthority
import loguru

def main():
    # 0. 初始化曲线参数（新增）
    init_curve_parameters()  # <-- 新增的初始化调用

    # 1. 参数解析
    args = args_parser()
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')
    # loguru.logger.info(args.device)
    # 2. 加载数据集
    train_dataset, test_dataset, user_groups = load_datasets(args)

    # 3. 初始化全局模型
    global_model = init_model(args, train_dataset)
    global_model.train()

    # 4. 初始化可信第三方
    ta = TrustedAuthority(q=2 ** 127 - 1)  # 使用大素数阶
    system_params = ta.get_system_parameters()

    # 5. 初始化客户端
    clients = {}
    for i in range(args.num_users):
        key_material = ta.generate_client_keys(i)
        clients[i] = FLClient(
            client_id=i,
            key_material=key_material,
            system_params=system_params,
            args=args
        )
        # 准备本地数据
        clients[i].prepare_local_data(train_dataset, user_groups[i])

    # 6. 初始化服务器
    model_dim = {name: param.shape for name, param in global_model.named_parameters()}
    server = FLServer(
        server_id=args.num_users,
        system_params=system_params,
        model_dim=model_dim,
        args=args
    )

    # 7. 公钥注册阶段
    # loguru.logger.info("\n=== 服务器端公钥注册阶段 ===")
    for client_id in clients:
        pub_info = clients[client_id].round0_prepare_public_keys()
        if pub_info:
            # 服务器注册公钥
            server.register_client_public_keys(client_id, pub_info)
            # loguru.logger.info(f"✅ 成功注册客户端{client_id}的公钥")

            # 客户端间交换公钥
            for other_id in clients:
                if other_id != client_id:
                    clients[other_id].other_public_keys[client_id] = {
                        "masking_public": pub_info["masking_public"],
                        "key_agreement_public": pub_info["key_agreement_public"]
                    }

    # 8. 开始训练
    train(args, global_model, test_dataset, clients, server)

def init_curve_parameters():
    """初始化BLS12-381曲线参数"""
    # 基础域模数 (BLS12-381曲线)
    field_modulus = 0x1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab

    # 配置FQ域
    FQ.field_modulus = field_modulus

    # 配置FQ2域 (二次扩域)
    FQ2.field_modulus = field_modulus
    FQ2.mc = [0, 1]  # x^2 + 1

    # 配置FQ12域 (十二次扩域)
    FQ12.field_modulus = field_modulus
    FQ12.mc = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]  # x^12 - 2x^6 + 2

def load_datasets(args):
    """完整的数据集加载实现"""
    if args.dataset == 'mnist':
        trans = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = datasets.MNIST('../data/mnist/', train=True, download=True, transform=trans)
        test_dataset = datasets.MNIST('../data/mnist/', train=False, download=True, transform=trans)
        user_groups = mnist_iid(train_dataset, args.num_users) if args.iid else mnist_noniid(train_dataset,
                                                                                             args.num_users)
    elif args.dataset == 'cifar':
        trans = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = datasets.CIFAR10('../data/cifar', train=True, download=True, transform=trans)
        test_dataset = datasets.CIFAR10('../data/cifar', train=False, download=True, transform=trans)
        user_groups = cifar_iid(train_dataset, args.num_users)
    else:
        exit('Error: unrecognized dataset')
    return train_dataset, test_dataset, user_groups

def init_model(args, dataset):
    """完整的模型初始化实现"""
    img_size = dataset[0][0].shape

    if args.model == 'cnn' and args.dataset == 'cifar':
        net = CNNCifar(args=args)
    elif args.model == 'cnn' and args.dataset == 'mnist':
        net = CNNMnist(args=args)
    elif args.model == 'mlp':
        len_in = 1
        for x in img_size:
            len_in *= x
        net = MLP(dim_in=len_in, dim_hidden=512, dim_out=args.num_classes)
    else:
        exit('Error: unrecognized model')

    return net.to(args.device)

# 2025.12.27.0
# def train(args, global_model, test_dataset, clients, server):
#     """修改后的训练过程，添加计算和通信开销统计"""
#     # 初始化统计变量
#     stats = {
#         # 客户端解决掉线问题的开销
#         'client_dropout': {
#             'key_sharing': {'compute_time': 0.0, 'send_bytes': 0, 'recv_bytes': 0},
#             'unmasking': {'compute_time': 0.0, 'send_bytes': 0},
#         },
#         # 服务器解决掉线问题的开销
#         'server_dropout': {
#             'compute_time': 0.0,
#             'recv_bytes': 0,
#         },
#         # 客户端验证开销
#         'client_verification': {
#             'generate': {'compute_time': 0.0, 'send_bytes': 0},
#             'verify': {'compute_time': 0.0, 'recv_bytes': 0},
#         },
#         # 服务器验证开销
#         'server_verification': {
#             'compute_time': 0.0,
#             'recv_bytes': 0,
#             'send_bytes': 0,
#         }
#     }
#
#     for round_num in range(args.epochs):
#         loguru.logger.info(f'\n=== Global Round {round_num + 1}/{args.epochs} ===')
#
#         # 1. 选择本轮参与的客户端和初始化本轮损失统计
#         selected_clients = sorted(clients.keys())[:args.num_users]
#         loguru.logger.info(f"Selected clients for this round: {selected_clients}")
#         round_loss_sum = 0.0
#         round_loss_count = 0
#
#         # 2. (Round 1)密钥共享 - 统计计算和通信开销
#         shares_received = False
#         # round1_start = time.time()
#         for client_id in selected_clients:
#             try:
#                 client_start = time.time()
#                 shares = clients[client_id].round1_key_sharing(selected_clients)
#                 stats['client_dropout']['key_sharing']['compute_time'] += time.time() - client_start
#
#                 if shares:
#                     for target_id, encrypted_share in shares.items():
#                         if target_id in clients:
#                             # 记录发送数据量
#                             stats['client_dropout']['key_sharing']['send_bytes'] += len(encrypted_share)
#                             # 记录接收数据量（对称的，每个发送对应一个接收）
#                             stats['client_dropout']['key_sharing']['recv_bytes'] += len(encrypted_share)
#
#                             clients[target_id].received_shares[client_id] = encrypted_share
#                     shares_received = True
#             except Exception as e:
#                 loguru.logger.info(f"Client {client_id} Round 1 error: {str(e)}")
#                 continue
#
#         if not shares_received:
#             loguru.logger.info("No shares received, skipping round")
#             continue
#         loguru.logger.info("------Round 1 密钥共享完成------")
#
#         # 3. (Round 2) 掩码输入和验证信息生成
#         masked_inputs = {}
#         verification_infos = {}
#         for client_id in selected_clients:
#             # 本地训练
#             loss = clients[client_id].local_train(copy.deepcopy(global_model))
#             loguru.logger.info(f'Client {client_id} training loss: {loss:.4f}')
#
#             # 记录本轮损失
#             round_loss_sum += loss
#             round_loss_count += 1
#
#             # 生成掩码输入
#             masked_data = clients[client_id].round2_mask_input(selected_clients)
#             if masked_data:
#                 masked_inputs[client_id] = masked_data
#
#             # 生成验证信息并统计计算开销
#             verify_start = time.time()
#             verification_data = clients[client_id].round2_generate_verification()
#             stats['client_verification']['generate']['compute_time'] += time.time() - verify_start
#             if verification_data:
#                 verification_infos[client_id] = verification_data
#
#         # 计算并输出本轮平均损失
#         avg_round_loss = round_loss_sum / round_loss_count if round_loss_count > 0 else 0.0
#         loguru.logger.info(f'Round {round_num + 1} Average Client Loss: {avg_round_loss:.4f}')
#
#         # 模拟掉线
#         dropout_num = min(int(len(selected_clients) * args.dropout_rate), len(selected_clients) - 1)
#         dropout_clients = set(random.sample(selected_clients, dropout_num)) if dropout_num > 0 else set()
#         submit_clients = [cid for cid in selected_clients if cid not in dropout_clients]
#         loguru.logger.info(f"Selected clients: {selected_clients}, Dropout clients: {dropout_clients}")
#
#         # 上传数据并统计通信开销（仅验证部分的通信）
#         for client_id in submit_clients:
#             if client_id in masked_inputs:
#                 combined_data = {
#                     **masked_inputs[client_id],
#                     **verification_infos[client_id]
#                 }
#                 # 仅计算 verification_infos[client_id] 的数据量
#                 verification_data_size = len(str(verification_infos[client_id]).encode('utf-8'))
#
#                 # 更新统计（仅 verification_infos 部分）
#                 stats['client_verification']['generate']['send_bytes'] += verification_data_size
#                 stats['server_verification']['recv_bytes'] += verification_data_size
#
#                 server.receive_client_data(client_id, 2, combined_data)
#         loguru.logger.info("------Round 2 掩码输入完成------")
#
#         if len(submit_clients) == 0:
#             loguru.logger.info("No clients submitted data, skipping round")
#             continue
#
#         # 4. (Round 3)解掩码 - 统计计算和通信开销
#         shares_for_server = {}
#         # unmasking_start = time.time()
#         for client_id in submit_clients:
#             try:
#                 client_start = time.time()
#                 decrypted_shares = clients[client_id].round3_unmasking(submit_clients,
#                                                                        clients[client_id].received_shares)
#                 stats['client_dropout']['unmasking']['compute_time'] += time.time() - client_start
#
#                 if decrypted_shares:
#                     # 估算份额数据大小
#                     shares_size = len(str(decrypted_shares).encode('utf-8'))
#                     stats['client_dropout']['unmasking']['send_bytes'] += shares_size
#                     stats['server_dropout']['recv_bytes'] += shares_size
#
#                     shares_for_server[client_id] = decrypted_shares
#             except Exception as e:
#                 loguru.logger.info(f"Client {client_id} Round 3 error: {str(e)}")
#                 continue
#         loguru.logger.info("------Round 3 客户端解密掩码份额完成------")
#
#         if not shares_for_server:
#             loguru.logger.info("No shares for aggregation, skipping round")
#             continue
#
#         # 5. (Round 3)服务器聚合 - 统计计算开销
#         # server_start = time.time()
#         server.receive_unmasking_shares(shares_for_server)
#         try:
#             # 分别聚合参数和验证信息
#             agg_params_start = time.time()
#             agg_params = server.aggregate_masked_params(
#                 round_num=2,
#                 online_clients=submit_clients,
#                 dropout_clients=dropout_clients
#             )
#             stats['server_dropout']['compute_time'] += time.time() - agg_params_start
#             loguru.logger.info("------Round 3 服务器聚合参数完成------")
#
#             verify_agg_start = time.time()
#             agg_verification = server.aggregate_verification_info(
#                 round_num=2,
#                 online_clients=submit_clients
#             )
#             stats['server_verification']['compute_time'] += time.time() - verify_agg_start
#             loguru.logger.info("------Round 3 服务器聚合验证信息完成------")
#
#             agg_result = {
#                 "sigma": agg_params,
#                 **agg_verification,
#                 "valid_clients": list(submit_clients)
#             }
#
#             if not agg_result or "sigma" not in agg_result:
#                 raise ValueError("Invalid aggregation result")
#             loguru.logger.info("------Round 3 服务器聚合操作完成------")
#         except Exception as e:
#             loguru.logger.info(f"Aggregation failed: {str(e)}")
#             continue
#
#         # 6.(Round 4) 客户端验证 - 统计计算和通信开销
#         verify_num = min(1, len(submit_clients))
#         verify_clients = random.sample(submit_clients, verify_num) if submit_clients else []
#
#         verification_results = []
#         # verify_start = time.time()
#         for client_id in verify_clients:
#             try:
#                 # 只计算 agg_verification 部分的数据量
#                 verification_size = len(str(agg_verification).encode('utf-8'))
#                 stats['client_verification']['verify']['recv_bytes'] += verification_size
#                 stats['server_verification']['send_bytes'] += verification_size
#
#                 client_start = time.time()
#                 is_valid = clients[client_id].round4_verification(agg_result)
#                 stats['client_verification']['verify']['compute_time'] += time.time() - client_start
#
#                 verification_results.append(is_valid)
#                 loguru.logger.info(f'Client {client_id} verification: {"Pass" if is_valid else "Fail"}')
#             except Exception as e:
#                 loguru.logger.info(f'Client {client_id} verification error: {str(e)}')
#                 verification_results.append(False)
#         loguru.logger.info("------Round 4 客户端验证操作完成------")
#
#         if not verification_results or not all(verification_results):
#             loguru.logger.info("Warning: Aggregation verification failed!")
#             continue
#
#         # 7. 更新全局模型
#         agg_params = agg_result["sigma"]
#         param_idx = 0
#         with torch.no_grad():
#             for param in global_model.parameters():
#                 param_size = param.numel()
#                 param_data = agg_params[param_idx:param_idx + param_size].reshape(param.shape)
#                 param.copy_(torch.from_numpy(param_data).to(args.device))
#                 param_idx += param_size
#
#         # 8. 测试
#         global_model.eval()
#         acc_test, loss_test = test_img(global_model, test_dataset, args)
#         loguru.logger.info(f'Global Round {round_num + 1} Test Accuracy: {acc_test:.2f}%, Test Loss: {loss_test:.4f}')
#
#     # 计算平均开销
#     num_clients = len(clients)
#     num_submit_clients = len(submit_clients) if submit_clients else 1
#     num_verify_clients = len(verify_clients) if verify_clients else 1
#
#     # 客户端解决掉线问题的平均开销
#     stats['client_dropout']['key_sharing']['avg_compute'] = stats['client_dropout']['key_sharing'][
#                                                                 'compute_time'] / num_clients
#     stats['client_dropout']['key_sharing']['avg_send'] = stats['client_dropout']['key_sharing'][
#                                                              'send_bytes'] / num_clients
#     stats['client_dropout']['key_sharing']['avg_recv'] = stats['client_dropout']['key_sharing'][
#                                                              'recv_bytes'] / num_clients
#
#     stats['client_dropout']['unmasking']['avg_compute'] = stats['client_dropout']['unmasking'][
#                                                               'compute_time'] / num_submit_clients
#     stats['client_dropout']['unmasking']['avg_send'] = stats['client_dropout']['unmasking'][
#                                                            'send_bytes'] / num_submit_clients
#
#     # 客户端验证的平均开销
#     stats['client_verification']['generate']['avg_compute'] = stats['client_verification']['generate'][
#                                                                   'compute_time'] / num_clients
#     stats['client_verification']['generate']['avg_send'] = stats['client_verification']['generate'][
#                                                                'send_bytes'] / num_submit_clients
#
#     stats['client_verification']['verify']['avg_compute'] = stats['client_verification']['verify'][
#                                                                 'compute_time'] / num_verify_clients
#     stats['client_verification']['verify']['avg_recv'] = stats['client_verification']['verify'][
#                                                              'recv_bytes'] / num_verify_clients
#
#     # 打印统计结果
#     loguru.logger.info("\n=== 计算和通信开销统计 ===")
#     loguru.logger.info("1. 客户端解决掉线问题开销:")
#     loguru.logger.info(
#         f"  密钥共享阶段 - 总计算时间: {stats['client_dropout']['key_sharing']['compute_time']:.4f}s, 平均: {stats['client_dropout']['key_sharing']['avg_compute']:.4f}s")
#     loguru.logger.info(
#         f"              总发送数据: {stats['client_dropout']['key_sharing']['send_bytes']} bytes, 平均: {stats['client_dropout']['key_sharing']['avg_send']:.2f} bytes")
#     loguru.logger.info(
#         f"              总接收数据: {stats['client_dropout']['key_sharing']['recv_bytes']} bytes, 平均: {stats['client_dropout']['key_sharing']['avg_recv']:.2f} bytes")
#
#     loguru.logger.info(
#         f"  解掩码阶段 - 总计算时间: {stats['client_dropout']['unmasking']['compute_time']:.4f}s, 平均: {stats['client_dropout']['unmasking']['avg_compute']:.4f}s")
#     loguru.logger.info(
#         f"            总发送数据: {stats['client_dropout']['unmasking']['send_bytes']} bytes, 平均: {stats['client_dropout']['unmasking']['avg_send']:.2f} bytes")
#
#     # 新增：单个用户解决掉线问题的总开销
#     client_dropout_total_compute = stats['client_dropout']['key_sharing']['avg_compute'] + \
#                                    stats['client_dropout']['unmasking']['avg_compute']
#     client_dropout_total_comm = (stats['client_dropout']['key_sharing']['avg_send'] +
#                                  stats['client_dropout']['key_sharing']['avg_recv'] +
#                                  stats['client_dropout']['unmasking']['avg_send'])
#     loguru.logger.info(
#         f"  单个用户掉线处理总开销 - 计算开销: {client_dropout_total_compute:.4f}s, 通信开销: {client_dropout_total_comm:.2f} bytes")
#
#     loguru.logger.info("\n2. 服务器解决掉线问题开销:")
#     loguru.logger.info(f"  总计算开销: {stats['server_dropout']['compute_time']:.4f}s")
#     loguru.logger.info(f"  总通信开销: {stats['server_dropout']['recv_bytes']} bytes")
#
#     loguru.logger.info("\n3. 客户端验证开销:")
#     loguru.logger.info(
#         f"  生成验证信息 - 总计算时间: {stats['client_verification']['generate']['compute_time']:.4f}s, 平均: {stats['client_verification']['generate']['avg_compute']:.4f}s")
#     loguru.logger.info(
#         f"              总发送数据: {stats['client_verification']['generate']['send_bytes']} bytes, 平均: {stats['client_verification']['generate']['avg_send']:.2f} bytes")
#     loguru.logger.info(
#         f"  验证阶段 - 总计算时间: {stats['client_verification']['verify']['compute_time']:.4f}s, 平均: {stats['client_verification']['verify']['avg_compute']:.4f}s")
#     loguru.logger.info(
#         f"          总接收数据: {stats['client_verification']['verify']['recv_bytes']} bytes, 平均: {stats['client_verification']['verify']['avg_recv']:.2f} bytes")
#
#     # 新增：单个用户验证的总开销
#     client_verify_total_compute = stats['client_verification']['generate']['avg_compute'] + \
#                                   stats['client_verification']['verify']['avg_compute']
#     client_verify_total_comm = stats['client_verification']['generate']['avg_send'] + \
#                                stats['client_verification']['verify']['avg_recv']
#     loguru.logger.info(
#         f"  单个用户验证总开销 - 计算开销: {client_verify_total_compute:.4f}s, 通信开销: {client_verify_total_comm:.2f} bytes")
#
#     loguru.logger.info("\n4. 服务器验证开销:")
#     loguru.logger.info(f"  总计算开销: {stats['server_verification']['compute_time']:.4f}s")
#     loguru.logger.info(f"  总通信开销: {stats['server_verification']['recv_bytes'] + stats['server_verification']['send_bytes'] * len(submit_clients)} bytes")
#
#     # 确保save目录存在
#     save_dir = os.path.join(os.getcwd(), 'save')
#     os.makedirs(save_dir, exist_ok=True)
#
#     # 根据实验类型保存数据
#     if args.exp_type == 'dropout_study':
#         # 掉线率实验文件名格式: fed_model_dataset_dropout_rate_expId.txt
#         filename = f"fed_{args.model}_{args.dataset}_{args.dropout_rate}_{args.num_users}_{args.epochs}_{args.exp_id}.txt"
#
#         with open(os.path.join(save_dir, filename), 'w') as f:
#             # 客户端掉线处理开销
#             f.write("\n【1.客户端掉线处理开销】\n")
#             f.write(f"计算开销：{client_dropout_total_compute:.4f}s\n")
#             f.write(f"通信开销：{client_dropout_total_comm:.2f} bytes\n")
#
#             # 服务器掉线处理开销
#             f.write("\n【2.服务器掉线处理开销】\n")
#             f.write(f"计算开销：{stats['server_dropout']['compute_time']:.4f}s\n")
#             f.write(f"通信开销：{stats['server_dropout']['recv_bytes']} bytes\n")
#
#             # 客户端验证开销
#             f.write("\n【3.客户端验证开销】\n")
#             f.write(f"计算开销：{client_verify_total_compute:.4f}s\n")
#             f.write(f"通信开销：{client_verify_total_comm:.2f} bytes\n")
#
#             # 服务器验证开销
#             f.write("\n【4.服务器验证开销】\n")
#             f.write(f"计算开销：{stats['server_verification']['compute_time']:.4f}s\n")
#             f.write(f"通信开销：{stats['server_verification']['recv_bytes'] + stats['server_verification']['send_bytes'] * len(submit_clients)} bytes\n")
#
#             # 测试结果和配置（仅掉线率实验保留）
#             f.write("\n【5.准确率与损失值测试结果】\n")
#             f.write(f"准确率: {acc_test:.2f}%\n")
#             f.write(f"损失值: {loss_test:.4f}\n")
#
#             f.write("\n【6.实验配置】\n")
#             f.write(f"本地训练轮数: {args.local_ep}\n")
#             f.write(f"本地批量大小: {args.local_bs}\n")
#             f.write(f"学习率: {args.lr}\n")
#
#     elif args.exp_type == 'epochs_study':
#         # 训练轮次实验文件名格式: fed_model_dataset_epochs_expId.txt
#         filename = f"fed_{args.model}_{args.dataset}_{args.dropout_rate}_{args.num_users}_{args.epochs}_{args.exp_id}.txt"
#
#         with open(os.path.join(save_dir, filename), 'w') as f:
#             # 客户端验证开销
#             f.write("\n【1.客户端验证开销】\n")
#             f.write(f"计算开销：{client_verify_total_compute:.4f}s\n")
#             f.write(f"通信开销：{client_verify_total_comm:.2f} bytes\n")
#
#             # 服务器验证开销
#             f.write("\n【2.服务器验证开销】\n")
#             f.write(f"计算开销：{stats['server_verification']['compute_time']:.4f}s\n")
#             f.write(f"通信开销：{stats['server_verification']['recv_bytes'] + stats['server_verification']['send_bytes']} bytes\n")
#
#             f.write("\n【3.实验配置】\n")
#             f.write(f"客户端数量: {args.num_users}\n")
#             f.write(f"本地训练轮数: {args.local_ep}\n")
#             f.write(f"本地批量大小: {args.local_bs}\n")
#             f.write(f"学习率: {args.lr}\n")

def train(args, global_model, test_dataset, clients, server):
    """修改后的训练过程，添加计算和通信开销统计"""
    # 初始化统计变量
    stats = {
        'client': {
            'compute': {
                'key_sharing': 0.0,
                'mask_input': 0.0,
                'generate_verification': 0.0,
                'unmasking': 0.0,
                'verify_server_data': 0.0,
                'total': 0.0
            },
            'communication': {
                'key_sharing_send': 0,
                'key_sharing_recv': 0,
                'mask_input': 0,
                'verification_info': 0,
                'unmask_shares': 0,
                'agg_result': 0,
                'total': 0
            }
        },
        'server': {
            'compute': {
                'aggregate_params': 0.0,
                'aggregate_verification': 0.0,
                'total': 0.0
            },
            'communication': {
                'receive_mask_input': 0,
                'receive_verification_info': 0,
                'receive_unmask_shares': 0,
                'broadcast_agg_result': 0,
                'total': 0
            }
        },
        'protocol': {
            'compute': 0.0,
            'communication': 0.0
        }
    }

    for round_num in range(args.epochs):
        loguru.logger.info(f'\n=== Global Round {round_num + 1}/{args.epochs} ===')

        # 1. 选择本轮参与的客户端和初始化本轮损失统计
        selected_clients = sorted(clients.keys())[:args.num_users]
        loguru.logger.info(f"Selected clients for this round: {selected_clients}")
        round_loss_sum = 0.0
        round_loss_count = 0

        # 2. (Round 1)密钥共享
        shares_received = False
        for client_id in selected_clients:
            try:
                # 统计客户端密钥共享计算开销
                client_start = time.time()
                shares = clients[client_id].round1_key_sharing(selected_clients)
                stats['client']['compute']['key_sharing'] += time.time() - client_start

                if shares:
                    for target_id, encrypted_share in shares.items():
                        if target_id in clients:
                            # 统计客户端密钥共享通信开销
                            share_size = len(encrypted_share)
                            stats['client']['communication']['key_sharing_send'] += share_size
                            stats['client']['communication']['key_sharing_recv'] += share_size

                            clients[target_id].received_shares[client_id] = encrypted_share
                    shares_received = True
            except Exception as e:
                loguru.logger.info(f"Client {client_id} Round 1 error: {str(e)}")
                continue

        if not shares_received:
            loguru.logger.info("No shares received, skipping round")
            continue
        loguru.logger.info("------Round 1 密钥共享完成------")

        # 3. (Round 2) 掩码输入和验证信息生成
        masked_inputs = {}
        verification_infos = {}
        for client_id in selected_clients:
            # 本地训练
            loss = clients[client_id].local_train(copy.deepcopy(global_model))
            loguru.logger.info(f'Client {client_id} training loss: {loss:.4f}')

            # 记录本轮损失
            round_loss_sum += loss
            round_loss_count += 1

            # 生成掩码输入
            mask_start = time.time()
            masked_data = clients[client_id].round2_mask_input(selected_clients)
            stats['client']['compute']['mask_input'] += time.time() - mask_start

            # 生成验证信息
            verify_start = time.time()
            verification_data = clients[client_id].round2_generate_verification()
            stats['client']['compute']['generate_verification'] += time.time() - verify_start

            if masked_data:
                masked_inputs[client_id] = masked_data
                # 统计掩码输入数据量
                mask_data_size = len(str(masked_data).encode('utf-8'))
                stats['client']['communication']['mask_input'] += mask_data_size
                stats['server']['communication']['receive_mask_input'] += mask_data_size

            if verification_data:
                verification_infos[client_id] = verification_data
                # 统计验证信息数据量
                verify_data_size = len(str(verification_data).encode('utf-8'))
                stats['client']['communication']['verification_info'] += verify_data_size
                stats['server']['communication']['receive_verification_info'] += verify_data_size

        # 计算并输出本轮平均损失
        avg_round_loss = round_loss_sum / round_loss_count if round_loss_count > 0 else 0.0
        loguru.logger.info(f'Round {round_num + 1} Average Client Loss: {avg_round_loss:.4f}')

        # 模拟掉线
        dropout_num = min(int(len(selected_clients) * args.dropout_rate), len(selected_clients) - 1)
        dropout_clients = set(random.sample(selected_clients, dropout_num)) if dropout_num > 0 else set()
        submit_clients = [cid for cid in selected_clients if cid not in dropout_clients]
        loguru.logger.info(f"Selected clients: {selected_clients}, Dropout clients: {dropout_clients}")

        # 上传数据
        for client_id in submit_clients:
            if client_id in masked_inputs:
                combined_data = {
                    **masked_inputs[client_id],
                    **verification_infos[client_id]
                }
                server.receive_client_data(client_id, 2, combined_data)
        loguru.logger.info("------Round 2 掩码输入完成------")

        if len(submit_clients) == 0:
            loguru.logger.info("No clients submitted data, skipping round")
            continue

        # 4. (Round 3)解掩码
        shares_for_server = {}
        for client_id in submit_clients:
            try:
                # 统计客户端解密掩码计算开销
                client_start = time.time()
                decrypted_shares = clients[client_id].round3_unmasking(submit_clients,
                                                                       clients[client_id].received_shares)
                stats['client']['compute']['unmasking'] += time.time() - client_start

                if decrypted_shares:
                    # 统计解密掩码份额数据量
                    shares_size = len(str(decrypted_shares).encode('utf-8'))
                    stats['client']['communication']['unmask_shares'] += shares_size
                    stats['server']['communication']['receive_unmask_shares'] += shares_size

                    shares_for_server[client_id] = decrypted_shares
            except Exception as e:
                loguru.logger.info(f"Client {client_id} Round 3 error: {str(e)}")
                continue
        loguru.logger.info("------Round 3 客户端解密掩码份额完成------")

        if not shares_for_server:
            loguru.logger.info("No shares for aggregation, skipping round")
            continue

        # 5. (Round 3)服务器聚合
        server.receive_unmasking_shares(shares_for_server)
        try:
            # 统计服务器聚合参数计算开销
            agg_params_start = time.time()
            agg_params = server.aggregate_masked_params(
                round_num=2,
                online_clients=submit_clients,
                dropout_clients=dropout_clients
            )
            stats['server']['compute']['aggregate_params'] = time.time() - agg_params_start
            loguru.logger.info("------Round 3 服务器聚合参数完成------")

            # 统计服务器聚合验证信息计算开销
            verify_agg_start = time.time()
            agg_verification = server.aggregate_verification_info(
                round_num=2,
                online_clients=submit_clients
            )
            stats['server']['compute']['aggregate_verification'] = time.time() - verify_agg_start
            loguru.logger.info("------Round 3 服务器聚合验证信息完成------")

            agg_result = {
                "sigma": agg_params,
                **agg_verification,
                "valid_clients": list(submit_clients)
            }

            # 统计聚合结果数据量
            agg_result_size = len(str(agg_result).encode('utf-8'))
            stats['client']['communication']['agg_result'] += agg_result_size
            stats['server']['communication']['broadcast_agg_result'] += agg_result_size * len(submit_clients)

            if not agg_result or "sigma" not in agg_result:
                raise ValueError("Invalid aggregation result")
            loguru.logger.info("------Round 3 服务器聚合操作完成------")
        except Exception as e:
            loguru.logger.info(f"Aggregation failed: {str(e)}")
            continue

        # 6.(Round 4) 客户端验证
        verify_num = min(1, len(submit_clients))
        verify_clients = random.sample(submit_clients, verify_num) if submit_clients else []

        verification_results = []
        for client_id in verify_clients:
            try:
                # 统计客户端验证计算开销
                client_start = time.time()
                is_valid = clients[client_id].round4_verification(agg_result)
                stats['client']['compute']['verify_server_data'] += time.time() - client_start

                verification_results.append(is_valid)
                loguru.logger.info(f'Client {client_id} verification: {"Pass" if is_valid else "Fail"}')
            except Exception as e:
                loguru.logger.info(f'Client {client_id} verification error: {str(e)}')
                verification_results.append(False)
        loguru.logger.info("------Round 4 客户端验证操作完成------")

        if not verification_results or not all(verification_results):
            loguru.logger.info("Warning: Aggregation verification failed!")
            continue

        # 7. 更新全局模型
        agg_params = agg_result["sigma"]
        param_idx = 0
        with torch.no_grad():
            for param in global_model.parameters():
                param_size = param.numel()
                param_data = agg_params[param_idx:param_idx + param_size].reshape(param.shape)
                param.copy_(torch.from_numpy(param_data).to(args.device))
                param_idx += param_size

        # 8. 测试
        global_model.eval()
        acc_test, loss_test = test_img(global_model, test_dataset, args)
        loguru.logger.info(f'Global Round {round_num + 1} Test Accuracy: {acc_test:.2f}%, Test Loss: {loss_test:.4f}')

    # 计算平均值
    num_clients = len(selected_clients) if selected_clients else 1
    num_submit_clients = len(submit_clients) if submit_clients else 1
    num_verify_clients = len(verify_clients) if verify_clients else 1
    num_epochs = args.epochs if args.epochs > 0 else 1

    # 计算单个客户端计算开销（每个轮次每个客户端的平均值）
    stats['client']['compute']['key_sharing'] /= (num_clients * num_epochs)
    stats['client']['compute']['mask_input'] /= (num_clients * num_epochs)
    stats['client']['compute']['generate_verification'] /= (num_clients * num_epochs)
    stats['client']['compute']['unmasking'] /= (num_submit_clients * num_epochs)
    stats['client']['compute']['verify_server_data'] /= (num_verify_clients * num_epochs)
    stats['client']['compute']['total'] = (stats['client']['compute']['key_sharing'] +
                                           stats['client']['compute']['mask_input'] +
                                           stats['client']['compute']['generate_verification'] +
                                           stats['client']['compute']['unmasking'] +
                                           stats['client']['compute']['verify_server_data'])

    # 计算服务器计算开销（每个轮次的平均值）
    stats['server']['compute']['aggregate_params'] /= num_epochs
    stats['server']['compute']['aggregate_verification'] /= num_epochs
    stats['server']['compute']['total'] = (stats['server']['compute']['aggregate_params'] +
                                           stats['server']['compute']['aggregate_verification'])

    # 计算协议运行计算开销
    stats['protocol']['compute'] = stats['client']['compute']['total'] + stats['server']['compute']['total']

    # 计算单个客户端通信开销（每个轮次每个客户端的平均值）
    stats['client']['communication']['key_sharing_send'] /= (num_clients * num_epochs)
    stats['client']['communication']['key_sharing_recv'] /= (num_clients * num_epochs)
    stats['client']['communication']['mask_input'] /= (num_submit_clients * num_epochs)
    stats['client']['communication']['verification_info'] /= (num_submit_clients * num_epochs)
    stats['client']['communication']['unmask_shares'] /= (num_submit_clients * num_epochs)
    stats['client']['communication']['agg_result'] /= (num_epochs)
    stats['client']['communication']['total'] = (stats['client']['communication']['key_sharing_send'] +
                                                 stats['client']['communication']['key_sharing_recv'] +
                                                 stats['client']['communication']['mask_input'] +
                                                 stats['client']['communication']['verification_info'] +
                                                 stats['client']['communication']['unmask_shares'] +
                                                 stats['client']['communication']['agg_result'])

    # 计算服务器通信开销（每个轮次的平均值）
    stats['server']['communication']['receive_mask_input'] = (
            stats['server']['communication']['receive_mask_input']
            / num_clients
            * num_submit_clients
            / num_epochs
    )
    stats['server']['communication']['receive_verification_info'] = (
            stats['server']['communication']['receive_verification_info']
            * num_submit_clients
            / (num_clients * num_epochs)
    )
    stats['server']['communication']['receive_unmask_shares'] /= num_epochs
    stats['server']['communication']['broadcast_agg_result'] /= num_epochs
    stats['server']['communication']['total'] = (stats['server']['communication']['receive_mask_input'] +
                                                 stats['server']['communication']['receive_verification_info'] +
                                                 stats['server']['communication']['receive_unmask_shares'] +
                                                 stats['server']['communication']['broadcast_agg_result'])

    # 计算协议运行通信开销
    client_key_sharing_send_original = stats['client']['communication']['key_sharing_send'] * (num_clients)
    client_key_sharing_recv_original = stats['client']['communication']['key_sharing_recv'] * (num_clients)
    client_mask_input_original = stats['client']['communication']['mask_input'] * (num_submit_clients)
    client_verification_info_original = stats['client']['communication']['verification_info'] * (num_submit_clients)
    client_unmask_shares_original = stats['client']['communication']['unmask_shares'] * (num_submit_clients)
    client_agg_result_original = stats['client']['communication']['agg_result'] * (num_submit_clients)

    # 所有客户端的通信开销
    all_clients_comm_total = (client_key_sharing_send_original +
                              client_key_sharing_recv_original +
                              client_mask_input_original +
                              client_verification_info_original +
                              client_unmask_shares_original +
                              client_agg_result_original)

    stats['protocol']['communication'] = all_clients_comm_total + stats['server']['communication']['total']

    # 打印统计结果
    # loguru.logger.info("\n=== 计算和通信开销统计 ===")
    # loguru.logger.info(f"单个客户端总计算开销: {stats['client']['compute']['total']:.4f}s")
    # loguru.logger.info(f"服务器总计算开销: {stats['server']['compute']['total']:.4f}s")
    # loguru.logger.info(f"协议运行总计算开销: {stats['protocol']['compute']:.4f}s")
    # loguru.logger.info(f"单个客户端总通信开销: {stats['client']['communication']['total']:.2f} bytes")
    # loguru.logger.info(f"服务器总通信开销: {stats['server']['communication']['total']:.2f} bytes")
    # loguru.logger.info(f"协议运行总通信开销: {stats['protocol']['communication']:.2f} bytes")
    loguru.logger.info("\n=== 计算和通信开销统计 ===")

    loguru.logger.info("\n1. 单个客户端计算开销:")
    loguru.logger.info(f"  密钥共享计算开销: {stats['client']['compute']['key_sharing'] * 1000:.2f} ms")
    loguru.logger.info(f"  掩码输入计算开销: {stats['client']['compute']['mask_input'] * 1000:.2f} ms")
    loguru.logger.info(f"  生成验证信息计算开销: {stats['client']['compute']['generate_verification'] * 1000:.2f} ms")
    loguru.logger.info(f"  解掩码计算开销: {stats['client']['compute']['unmasking'] * 1000:.2f} ms")
    loguru.logger.info(f"  验证服务器数据计算开销: {stats['client']['compute']['verify_server_data'] * 1000:.2f} ms")
    loguru.logger.info(f"  单个客户端总计算开销: {stats['client']['compute']['total'] * 1000:.2f} ms")

    loguru.logger.info("\n2. 服务器计算开销:")
    loguru.logger.info(f"  聚合参数计算开销: {stats['server']['compute']['aggregate_params'] * 1000:.2f} ms")
    loguru.logger.info(f"  聚合验证信息计算开销: {stats['server']['compute']['aggregate_verification'] * 1000:.2f} ms")
    loguru.logger.info(f"  服务器总计算开销: {stats['server']['compute']['total'] * 1000:.2f} ms")

    loguru.logger.info(f"\n3. 协议运行计算开销: {stats['protocol']['compute'] * 1000:.2f} ms")

    loguru.logger.info("\n4. 单个客户端通信开销:")
    loguru.logger.info(f"  密钥共享发送数据量: {stats['client']['communication']['key_sharing_send']:.2f} bytes")
    loguru.logger.info(f"  密钥共享接收数据量: {stats['client']['communication']['key_sharing_recv']:.2f} bytes")
    loguru.logger.info(f"  掩码输入数据量: {stats['client']['communication']['mask_input']:.2f} bytes")
    loguru.logger.info(f"  验证信息数据量: {stats['client']['communication']['verification_info']:.2f} bytes")
    loguru.logger.info(f"  解掩码份额数据量: {stats['client']['communication']['unmask_shares']:.2f} bytes")
    loguru.logger.info(f"  接收聚合结果数据量: {stats['client']['communication']['agg_result']:.2f} bytes")
    loguru.logger.info(f"  单个客户端总通信开销: {stats['client']['communication']['total']:.2f} bytes")

    loguru.logger.info("\n5. 服务器通信开销:")
    loguru.logger.info(f"  接收掩码输入数据量: {stats['server']['communication']['receive_mask_input']:.2f} bytes")
    loguru.logger.info(
        f"  接收验证信息数据量: {stats['server']['communication']['receive_verification_info']:.2f} bytes")
    loguru.logger.info(f"  接收解掩码份额数据量: {stats['server']['communication']['receive_unmask_shares']:.2f} bytes")
    loguru.logger.info(f"  广播聚合结果数据量: {stats['server']['communication']['broadcast_agg_result']:.2f} bytes")
    loguru.logger.info(f"  服务器总通信开销: {stats['server']['communication']['total']:.2f} bytes")

    loguru.logger.info(f"\n6. 协议运行通信开销: {stats['protocol']['communication']:.2f} bytes")

    # 保存结果到文件
    save_dir = os.path.join(os.getcwd(), 'save')
    os.makedirs(save_dir, exist_ok=True)

    filename = f"fed_{args.model}_{args.dataset}_{args.dropout_rate}_{args.num_users}_{args.epochs}_{args.exp_id}.txt"
    with open(os.path.join(save_dir, filename), 'w') as f:
        f.write("=== 联邦学习安全聚合协议开销统计 ===\n\n")

        f.write("【1.单个客户端计算开销】\n")
        f.write(f"密钥共享计算开销: {stats['client']['compute']['key_sharing'] * 1000:.2f} ms\n")
        f.write(f"掩码输入计算开销: {stats['client']['compute']['mask_input'] * 1000:.2f} ms\n")
        f.write(f"验证信息生成计算开销: {stats['client']['compute']['generate_verification'] * 1000:.2f} ms\n")
        f.write(f"解密掩码计算开销: {stats['client']['compute']['unmasking'] * 1000:.2f} ms\n")
        f.write(f"验证服务器数据计算开销: {stats['client']['compute']['verify_server_data'] * 1000:.2f} ms\n")
        f.write(f"单个客户端总计算开销: {stats['client']['compute']['total'] * 1000:.2f} ms\n\n")

        f.write("【2.服务器计算开销】\n")
        f.write(f"聚合参数计算开销: {stats['server']['compute']['aggregate_params'] * 1000:.2f} ms\n")
        f.write(f"聚合验证信息计算开销: {stats['server']['compute']['aggregate_verification'] * 1000:.2f} ms\n")
        f.write(f"服务器总计算开销: {stats['server']['compute']['total'] * 1000:.2f} ms\n\n")

        f.write("【3.协议运行计算开销】\n")
        f.write(f"总计算开销: {stats['protocol']['compute'] * 1000:.2f} ms\n\n")

        f.write("【4.单个客户端通信开销】\n")
        f.write(f"密钥共享发送数据量: {stats['client']['communication']['key_sharing_send']:.2f} bytes\n")
        f.write(f"密钥共享接收数据量: {stats['client']['communication']['key_sharing_recv']:.2f} bytes\n")
        f.write(f"掩码输入数据量: {stats['client']['communication']['mask_input']:.2f} bytes\n")
        f.write(f"验证信息数据量: {stats['client']['communication']['verification_info']:.2f} bytes\n")
        f.write(f"解密掩码份额数据量: {stats['client']['communication']['unmask_shares']:.2f} bytes\n")
        f.write(f"接收聚合结果数据量: {stats['client']['communication']['agg_result']:.2f} bytes\n")
        f.write(f"单个客户端总通信开销: {stats['client']['communication']['total']:.2f} bytes\n\n")

        f.write("【5.服务器通信开销】\n")
        f.write(f"接收掩码输入数据量: {stats['server']['communication']['receive_mask_input']:.2f} bytes\n")
        f.write(f"接收验证信息数据量: {stats['server']['communication']['receive_verification_info']:.2f} bytes\n")
        f.write(f"接收解密掩码份额数据量: {stats['server']['communication']['receive_unmask_shares']:.2f} bytes\n")
        f.write(f"发送聚合结果数据量: {stats['server']['communication']['broadcast_agg_result']:.2f} bytes\n")
        f.write(f"服务器总通信开销: {stats['server']['communication']['total']:.2f} bytes\n\n")

        f.write("【6.协议运行通信开销】\n")
        f.write(f"总通信开销: {stats['protocol']['communication']:.2f} bytes\n\n")

        f.write("【7.准确率与损失值测试结果】\n")
        f.write(f"测试准确率: {acc_test:.2f}%\n")
        f.write(f"测试损失值: {loss_test:.4f}\n\n")

        f.write("【8.实验配置】\n")
        f.write(f"本地训练轮数: {args.local_ep}\n")
        f.write(f"本地批量大小: {args.local_bs}\n")
        f.write(f"学习率: {args.lr}\n")
        f.write(f"SGD动量: {args.momentum}\n")
        f.write(f"客户端数量: {args.num_users}\n")
        f.write(f"掉线率: {args.dropout_rate}\n")
        f.write(f"总训练轮数: {args.epochs}\n")



if __name__ == '__main__':
    main()

