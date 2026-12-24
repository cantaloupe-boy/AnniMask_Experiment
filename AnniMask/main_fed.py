import matplotlib
from torch import nn

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import copy
import numpy as np
from torchvision import datasets, transforms
import torch
import random
from typing import Dict, Any, List, Set
from utils.sampling import mnist_iid, mnist_noniid, cifar_iid
from utils.options import args_parser
from models.Nets import MLP, CNNMnist, CNNCifar
from models.test import test_img
from utils.crypto_utils import CryptoUtils, LinearHomomorphicHash
from utils.noise_manager import NoiseManager
from utils.client import FLClient
from utils.server import FLServer
from utils.broadcast import BroadcastChannel
import time
import sys
import os
import loguru

def main():
    args = args_parser()
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')

    # 1. 加载数据集
    dataset_train, dataset_test, dict_users = load_datasets(args)

    # 2. 初始化模型
    net_glob = initialize_model(args, dataset_train)
    net_glob.train()

    # 3. 初始化安全组件
    crypto = CryptoUtils()
    key_pairs = {i: crypto.generate_key_pair() for i in range(args.num_users + 2)}
    hash_params = crypto.generate_hash_params()

    # 修改：初始化NoiseManager时传入公钥
    noise_mgr = NoiseManager(args.num_users, {k: key_pairs[k][1] for k in key_pairs}, args=args)

    layer_shapes = {name: param.shape for name, param in net_glob.named_parameters()}
    layer_dims = {name: int(np.prod(shape)) for name, shape in layer_shapes.items()}

    # 4. 初始化客户端和服务器
    clients = {
        i: FLClient(
            i, key_pairs[i][0],
            {k: key_pairs[k][1] for k in key_pairs},
            {},  # 初始为空（不再预分配噪声）
            {},  # 初始为空
            hash_params,
            layer_dims,
            args
        ) for i in range(args.num_users)
    }

    # 设置客户端的u_i值
    noise_data = noise_mgr.generate_round_noise(list(range(args.num_users)))
    for client_id in clients:
        clients[client_id].set_u_value(noise_data['client_u_values'][client_id])

    servers = [
        FLServer(
            len(key_pairs) - 2, key_pairs[len(key_pairs) - 2][0],
            {k: key_pairs[k][1] for k in key_pairs},
            {},  # 初始为空
            hash_params,
            layer_shapes,
            noise_mgr.k1  # 服务器1保存k1
        ),
        FLServer(
            len(key_pairs) - 1, key_pairs[len(key_pairs) - 1][0],
            {k: key_pairs[k][1] for k in key_pairs},
            {},  # 初始为空
            hash_params,
            layer_shapes,
            noise_mgr.k2  # 服务器2保存k2
        )
    ]

    # 5. 训练循环
    train(args, net_glob, dataset_train, dataset_test, dict_users, clients, servers, noise_mgr, layer_shapes)

def load_datasets(args):
    if args.dataset == 'mnist':
        trans = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        dataset_train = datasets.MNIST('../data/mnist/', train=True, download=True, transform=trans)
        dataset_test = datasets.MNIST('../data/mnist/', train=False, download=True, transform=trans)
        dict_users = mnist_iid(dataset_train, args.num_users) if args.iid else mnist_noniid(dataset_train,
                                                                                            args.num_users)
    elif args.dataset == 'cifar':
        trans = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        dataset_train = datasets.CIFAR10('../data/cifar', train=True, download=True, transform=trans)
        dataset_test = datasets.CIFAR10('../data/cifar', train=False, download=True, transform=trans)
        dict_users = cifar_iid(dataset_train, args.num_users)
    else:
        exit('Error: unrecognized dataset')
    return dataset_train, dataset_test, dict_users

def initialize_model(args, dataset_train):
    img_size = dataset_train[0][0].shape

    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    if args.model == 'cnn' and args.dataset == 'cifar':
        model = CNNCifar(args=args)
    elif args.model == 'cnn' and args.dataset == 'mnist':
        model = CNNMnist(args=args)
    elif args.model == 'mlp':
        len_in = 1
        for x in img_size:
            len_in *= x
        model = MLP(dim_in=len_in, dim_hidden=512, dim_out=args.num_classes)
    else:
        exit('Error: unrecognized model')

    model.apply(init_weights)
    return model.to(args.device)

# def train(args, net_glob, dataset_train, dataset_test, dict_users, clients, servers, noise_mgr, layer_shapes):
#     loss_train = []
#     acc_test = []
#
#     for epoch in range(args.epochs):
#         print(f'\n=== Round {epoch + 1}/{args.epochs} ===')
#         BroadcastChannel().clear()
#
#         # 1. 随机选择部分客户端
#         selected_clients = sorted(clients.keys())[:args.num_users]
#         print(f"Selected clients for this round: {selected_clients}")
#
#         # 2. 生成并分发λ值
#         lambda_data = noise_mgr.generate_round_noise(selected_clients)
#         args.lambda_0 = lambda_data['lambda_0']
#         args.lambda_1 = lambda_data['lambda_1']
#         print(f"Global λ values: λ0={args.lambda_0}, λ1={args.lambda_1}")
#
#         # 3. 本地训练（客户端自主生成掩码）
#         round_loss = []
#         trained_clients = []
#         broadcast_data = {}
#         for idx in selected_clients:
#             try:
#                 # 准备数据
#                 clients[idx].prepare_local_data(dataset_train, dict_users[idx])
#
#                 # 第一步：本地训练
#                 loss, trained_params = clients[idx].local_training(copy.deepcopy(net_glob))
#
#                 # 第二步：添加掩码
#                 server_data = clients[idx].add_masks_to_params(trained_params)
#
#                 # 第三步：生成验证数据
#                 client_broadcast = clients[idx].generate_verification_data(server_data)
#
#                 # 保存结果
#                 trained_clients.append(idx)
#                 broadcast_data[idx] = {
#                     'client_id': idx,
#                     'layers': client_broadcast['layers'],
#                     'server1': server_data['server1'],
#                     'server2': server_data['server2']
#                 }
#                 print(f'Client {idx}: Training completed, Loss {float(loss):.4f}')
#
#             except Exception as e:
#                 print(f"Client {idx} error: {str(e)}")
#                 continue
#
#         # 4. 模拟客户端掉线
#         num_drop = max(1, int(args.dropout_rate * len(trained_clients)))
#         dropout_clients = set(random.sample(trained_clients, num_drop))
#         submit_clients = [idx for idx in trained_clients if idx not in dropout_clients]
#
#         # 5. 服务器接收数据
#         valid_clients = []
#         for idx in submit_clients:
#             if not servers[0].receive_client_data(idx, broadcast_data[idx]['server1']):
#                 continue
#             if not servers[1].receive_client_data(idx, broadcast_data[idx]['server2']):
#                 continue
#             valid_clients.append(idx)
#
#         # 6. 服务器聚合验证
#         try:
#             s1_hashes, s1_sigs = servers[0].prepare_aggregation_proof(valid_clients, broadcast_data)
#             s2_hashes, s2_sigs = servers[1].prepare_aggregation_proof(valid_clients, broadcast_data)
#
#             s1_verification = servers[0].verify_aggregation(valid_clients, broadcast_data, s2_hashes, s2_sigs)
#             s2_verification = servers[1].verify_aggregation(valid_clients, broadcast_data, s1_hashes, s1_sigs)
#
#             dropped_clients = set(trained_clients) - set(valid_clients)
#
#             s1_result = servers[0].finalize_aggregation(
#                 compensation_noise={},
#                 peer_signatures=s2_sigs,
#                 verification_passed=s1_verification,
#                 dropped_clients=dropped_clients
#             )
#             s2_result = servers[1].finalize_aggregation(
#                 compensation_noise={},
#                 peer_signatures=s1_sigs,
#                 verification_passed=s2_verification,
#                 dropped_clients=dropped_clients
#             )
#
#             # 合并两个服务器的掉线客户端信息
#             dropped_info = {}
#             for client_id in dropped_clients:
#                 u_j1 = s1_result['dropped_clients_info'].get(client_id, 0)
#                 u_j2 = s2_result['dropped_clients_info'].get(client_id, 0)
#                 dropped_info[client_id] = (u_j1, u_j2)
#
#             if not (s1_result.get('verification_passed', False) and
#                     s2_result.get('verification_passed', False)):
#                 print("Aggregation verification failed, skipping this round")
#                 continue
#
#             # 7. 客户端验证并聚合
#             final_params = None
#             active_clients = len(submit_clients) if submit_clients else 1
#             for idx in valid_clients:
#                 try:
#                     # 1. 验证
#                     if not clients[idx].verify_server_data(s1_result, s2_result):
#                         print(f"Client {idx} 验证失败")
#                         continue
#
#                     # 2. 计算掩码（可在此处添加时间统计）
#                     compensation = clients[idx].calculate_dropout_compensation(s1_result, dropped_info)
#
#                     # 3. 聚合
#                     final_params = clients[idx].aggregate_params(
#                         s1_result, s2_result, compensation,
#                         s1_result['online_clients']
#                     )
#                     break
#
#                 except Exception as e:
#                     print(f"Client {idx} 处理错误: {str(e)}")
#                     continue
#
#             if final_params is None:
#                 print("No valid client updates in this round")
#                 continue
#
#             # 8. 更新全局模型
#             net_glob.load_state_dict(final_params)
#
#         except Exception as e:
#             print(f"Server error: {str(e)}")
#             continue
#
#         # 9. 测试
#         net_glob.eval()
#         acc_train, loss_train = test_img(net_glob, dataset_train, args)
#         acc_test, loss_test = test_img(net_glob, dataset_test, args)
#         print("Training accuracy: {:.2f}".format(acc_train))
#         print("Testing accuracy: {:.2f}".format(acc_test))

# 2025.12.27.0
# def train(args, net_glob, dataset_train, dataset_test, dict_users, clients, servers, noise_mgr, layer_shapes):
#     # 初始化统计变量
#     stats = {
#         # 客户端解决掉线问题的开销
#         'client_dropout': {
#             'compensation': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'recv_bytes': 0,  # 总接收数据量(bytes)
#                 'avg_compute': 0.0,  # 平均计算时间(ms)
#                 'avg_recv': 0  # 平均接收数据量(bytes)
#             }
#         },
#         # 服务器解决掉线问题的开销
#         'server_dropout': {
#             'finalize': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'send_bytes': 0  # 总发送数据量(bytes)
#             }
#         },
#         # 客户端验证开销
#         'client_verification': {
#             'generate': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'send_bytes': 0,  # 总发送数据量(bytes)
#                 'avg_compute': 0.0,  # 平均计算时间(ms)
#                 'avg_send': 0  # 平均发送数据量(bytes)
#             },
#             'verify': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'recv_bytes': 0,  # 总接收数据量(bytes)
#                 'avg_compute': 0.0,  # 平均计算时间(ms)
#                 'avg_recv': 0  # 平均接收数据量(bytes)
#             }
#         },
#         # 服务器验证开销
#         'server_verification': {
#             'prepare': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'recv_bytes': 0,  # 总接收数据量(bytes)
#                 'send_bytes': 0  # 总发送数据量(bytes)
#             },
#             'verify': {
#                 'compute_time': 0.0  # 总计算时间(ms)
#             }
#         }
#     }
#
#     for epoch in range(args.epochs):
#         loguru.logger.info(f'\n=== Round {epoch + 1}/{args.epochs} ===')
#         BroadcastChannel().clear()
#
#         # 1. 随机选择部分客户端
#         selected_clients = sorted(clients.keys())[:args.num_users]
#         loguru.logger.info(f"Selected clients for this round: {selected_clients}")
#
#         # 2. 生成并分发λ值
#         lambda_data = noise_mgr.generate_round_noise(selected_clients)
#         args.lambda_0 = lambda_data['lambda_0']
#         args.lambda_1 = lambda_data['lambda_1']
#         # loguru.logger.info(f"Global λ values: λ0={args.lambda_0}, λ1={args.lambda_1}")
#
#         # 3. 本地训练（客户端自主生成掩码）
#         round_loss = []
#         trained_clients = []
#         broadcast_data = {}
#
#         # 统计客户端验证生成阶段
#         for idx in selected_clients:
#             try:
#                 # 准备数据
#                 clients[idx].prepare_local_data(dataset_train, dict_users[idx])
#
#                 # 第一步：本地训练
#                 loss, trained_params = clients[idx].local_training(copy.deepcopy(net_glob))
#
#                 # 第二步：添加掩码
#                 server_data = clients[idx].add_masks_to_params(trained_params)
#
#                 # 第三步：生成验证数据（统计计算时间和数据量）
#                 generate_start = time.time()
#                 client_broadcast = clients[idx].generate_verification_data(server_data)
#                 stats['client_verification']['generate']['compute_time'] += (time.time() - generate_start) * 1000  # 转换为毫秒
#                 verification_data_size = len(str(client_broadcast).encode('utf-8'))
#                 stats['client_verification']['generate']['send_bytes'] += verification_data_size
#
#                 # 保存结果
#                 trained_clients.append(idx)
#                 broadcast_data[idx] = {
#                     'client_id': idx,
#                     'layers': client_broadcast['layers'],
#                     'server1': server_data['server1'],
#                     'server2': server_data['server2']
#                 }
#                 loguru.logger.info(f'Client {idx}: training loss {float(loss):.4f}')
#
#             except Exception as e:
#                 loguru.logger.info(f"Client {idx} error: {str(e)}")
#                 continue
#
#         # 4. 模拟客户端掉线
#         num_drop = max(1, int(args.dropout_rate * len(trained_clients)))
#         dropout_clients = set(random.sample(trained_clients, num_drop))
#         submit_clients = [idx for idx in trained_clients if idx not in dropout_clients]
#
#         # 5. 服务器接收数据
#         valid_clients = []
#         for idx in submit_clients:
#             if not servers[0].receive_client_data(idx, broadcast_data[idx]['server1']):
#                 continue
#             if not servers[1].receive_client_data(idx, broadcast_data[idx]['server2']):
#                 continue
#             valid_clients.append(idx)
#
#         # 6. 服务器聚合验证
#         try:
#             # 统计服务器验证准备阶段
#             prepare_start = time.time()
#             s1_hashes, s1_sigs = servers[0].prepare_aggregation_proof(valid_clients, broadcast_data)
#             s2_hashes, s2_sigs = servers[1].prepare_aggregation_proof(valid_clients, broadcast_data)
#             stats['server_verification']['prepare']['compute_time'] += (time.time() - prepare_start) * 500  # 除以2并转换为毫秒
#
#             # 统计服务器验证通信数据量
#             sigs_size = len(str(s1_sigs).encode('utf-8')) + len(str(s2_sigs).encode('utf-8'))
#             stats['server_verification']['prepare']['recv_bytes'] += verification_data_size * len(valid_clients)
#             stats['server_verification']['prepare']['send_bytes'] += sigs_size // 2
#
#             # 统计服务器验证阶段
#             verify_start = time.time()
#             s1_verification = servers[0].verify_aggregation(valid_clients, broadcast_data, s2_hashes, s2_sigs)
#             s2_verification = servers[1].verify_aggregation(valid_clients, broadcast_data, s1_hashes, s1_sigs)
#             stats['server_verification']['verify']['compute_time'] += (time.time() - verify_start) * 500  # 除以2并转换为毫秒
#
#             dropped_clients = set(trained_clients) - set(valid_clients)
#
#             # 统计服务器解决掉线问题的计算时间和通信数据量
#             finalize_start = time.time()
#             s1_result = servers[0].finalize_aggregation(
#                 compensation_noise={},
#                 peer_signatures=s2_sigs,
#                 verification_passed=s1_verification,
#                 dropped_clients=dropped_clients
#             )
#             stats['server_dropout']['finalize']['compute_time'] += (time.time() - finalize_start) * 1000  # 转换为毫秒
#
#             # 统计服务器掉线处理通信数据量
#             dropped_info_size = 0
#             for client_id in dropped_clients:
#                 u_j1 = s1_result['dropped_clients_info'].get(client_id, 0)
#                 dropped_info_size += len(str(u_j1).encode('utf-8'))
#             stats['server_dropout']['finalize']['send_bytes'] += dropped_info_size * len(submit_clients)
#
#             s2_result = servers[1].finalize_aggregation(
#                 compensation_noise={},
#                 peer_signatures=s1_sigs,
#                 verification_passed=s2_verification,
#                 dropped_clients=dropped_clients
#             )
#
#             # 合并两个服务器的掉线客户端信息
#             dropped_info = {}
#             for client_id in dropped_clients:
#                 u_j1 = s1_result['dropped_clients_info'].get(client_id, 0)
#                 u_j2 = s2_result['dropped_clients_info'].get(client_id, 0)
#                 dropped_info[client_id] = (u_j1, u_j2)
#                 # 统计客户端解决掉线问题的通信数据量
#                 stats['client_dropout']['compensation']['recv_bytes'] += len(str(u_j1).encode('utf-8')) + len(
#                     str(u_j2).encode('utf-8'))
#
#             if not (s1_result.get('verification_passed', False) and
#                     s2_result.get('verification_passed', False)):
#                 loguru.logger.info("Aggregation verification failed, skipping this round")
#                 continue
#
#             # 7. 客户端验证并聚合
#             final_params = None
#             active_clients = len(submit_clients) if submit_clients else 1
#
#             # 统计客户端验证阶段
#             for idx in valid_clients:
#                 try:
#                     # 1. 验证
#                     verify_start = time.time()
#                     if not clients[idx].verify_server_data(s1_result, s2_result):
#                         loguru.logger.info(f"Client {idx} 验证失败")
#                         continue
#                     stats['client_verification']['verify']['compute_time'] += (time.time() - verify_start) * 1000  # 转换为毫秒
#                     stats['client_verification']['verify']['recv_bytes'] += len(str(s1_sigs).encode('utf-8')) + len(
#                         str(s2_sigs).encode('utf-8'))
#
#                     # 2. 计算掩码（统计客户端解决掉线问题的计算时间）
#                     comp_start = time.time()
#                     compensation = clients[idx].calculate_dropout_compensation(s1_result, dropped_info)
#                     stats['client_dropout']['compensation']['compute_time'] += (time.time() - comp_start) * 1000  # 转换为毫秒
#
#                     # 3. 聚合
#                     final_params = clients[idx].aggregate_params(
#                         s1_result, s2_result, compensation,
#                         s1_result['online_clients']
#                     )
#                     break
#
#                 except Exception as e:
#                     loguru.logger.info(f"Client {idx} 处理错误: {str(e)}")
#                     continue
#
#             if final_params is None:
#                 loguru.logger.info("No valid client updates in this round")
#                 continue
#
#             # 8. 更新全局模型
#             net_glob.load_state_dict(final_params)
#
#         except Exception as e:
#             loguru.logger.info(f"Server error: {str(e)}")
#             continue
#
#         # 9. 测试
#         net_glob.eval()
#         acc_train, loss_train = test_img(net_glob, dataset_train, args)
#         acc_test, loss_test = test_img(net_glob, dataset_test, args)
#         loguru.logger.info("Training accuracy: {:.2f}%, Training loss: {:.4f}".format(acc_train, loss_train))
#         loguru.logger.info("Testing accuracy: {:.2f}%, Testing loss: {:.4f}".format(acc_test, loss_test))
#
#     # 计算平均开销
#     num_clients = len(selected_clients) if selected_clients else 1
#     num_submit_clients = len(submit_clients) if submit_clients else 1
#     num_valid_clients = len(valid_clients) if valid_clients else 1
#     # print(f"num_submit_clients = {num_submit_clients}")
#     # print(f"num_valid_clients = {num_valid_clients}")
#
#     # 客户端解决掉线问题的平均开销
#     stats['client_dropout']['compensation']['avg_compute'] = stats['client_dropout']['compensation']['compute_time'] / num_submit_clients
#     stats['client_dropout']['compensation']['avg_recv'] = stats['client_dropout']['compensation']['recv_bytes']
#
#     # 客户端验证的平均开销
#     stats['client_verification']['generate']['avg_compute'] = stats['client_verification']['generate']['compute_time'] / num_clients
#     stats['client_verification']['generate']['avg_send'] = stats['client_verification']['generate']['send_bytes'] / num_clients
#     stats['client_verification']['verify']['avg_compute'] = stats['client_verification']['verify']['compute_time'] / num_valid_clients
#     stats['client_verification']['verify']['avg_recv'] = stats['client_verification']['verify']['recv_bytes'] / num_valid_clients
#
#     # 打印统计结果
#     loguru.logger.info("\n=== 计算和通信开销统计 ===")
#     loguru.logger.info("1. 客户端解决掉线问题开销:")
#     loguru.logger.info(f"  补偿计算阶段 - 总计算时间: {stats['client_dropout']['compensation']['compute_time']:.2f} ms")
#     loguru.logger.info(f"                平均计算时间: {stats['client_dropout']['compensation']['avg_compute']:.2f} ms")
#     loguru.logger.info(f"                总接收数据: {stats['client_dropout']['compensation']['recv_bytes']} bytes")
#     loguru.logger.info(f"                平均接收数据: {stats['client_dropout']['compensation']['avg_recv']:.2f} bytes")
#
#     loguru.logger.info("\n2. 服务器解决掉线问题开销:")
#     loguru.logger.info(f"  最终聚合阶段 - 总计算时间: {stats['server_dropout']['finalize']['compute_time']:.2f} ms")
#     loguru.logger.info(f"                总发送数据: {stats['server_dropout']['finalize']['send_bytes']} bytes")
#
#     loguru.logger.info("\n3. 客户端验证开销:")
#     loguru.logger.info(
#         f"  生成验证信息 - 总计算时间: {stats['client_verification']['generate']['compute_time']:.2f} ms")
#     loguru.logger.info(f"              平均计算时间: {stats['client_verification']['generate']['avg_compute']:.2f} ms")
#     loguru.logger.info(f"              总发送数据: {stats['client_verification']['generate']['send_bytes']} bytes")
#     loguru.logger.info(f"              平均发送数据: {stats['client_verification']['generate']['avg_send']:.2f} bytes")
#     loguru.logger.info(f"  验证阶段 - 总计算时间: {stats['client_verification']['verify']['compute_time']:.2f} ms")
#     loguru.logger.info(f"          平均计算时间: {stats['client_verification']['verify']['avg_compute']:.2f} ms")
#     loguru.logger.info(f"          总接收数据: {stats['client_verification']['verify']['recv_bytes']} bytes")
#     loguru.logger.info(f"          平均接收数据: {stats['client_verification']['verify']['avg_recv']:.2f} bytes")
#
#     loguru.logger.info("\n4. 服务器验证开销:")
#     loguru.logger.info(f"  准备阶段 - 总计算时间: {stats['server_verification']['prepare']['compute_time']:.2f} ms")
#     loguru.logger.info(f"          总接收数据: {stats['server_verification']['prepare']['recv_bytes']} bytes")
#     loguru.logger.info(f"          总发送数据: {stats['server_verification']['prepare']['send_bytes']} bytes")
#     loguru.logger.info(f"  验证阶段 - 总计算时间: {stats['server_verification']['verify']['compute_time']:.2f} ms")
#
#     # 保存结果到文件
#     save_dir = os.path.join(os.getcwd(), 'save')
#     os.makedirs(save_dir, exist_ok=True)
#
#     filename = f"fed_{args.model}_{args.dataset}_{args.dropout_rate}_{args.num_users}_{args.epochs}_{args.exp_id}.txt"
#     with open(os.path.join(save_dir, filename), 'w') as f:
#         f.write("\n【1.客户端掉线处理开销】\n")
#         f.write(f"计算开销: {stats['client_dropout']['compensation']['avg_compute']:.2f} ms\n")
#         f.write(f"通信开销: {stats['client_dropout']['compensation']['avg_recv']:.2f} bytes\n")
#
#         f.write("\n【2.服务器掉线处理开销】\n")
#         f.write(f"计算开销: {stats['server_dropout']['finalize']['compute_time']:.2f} ms\n")
#         f.write(f"通信开销: {stats['server_dropout']['finalize']['send_bytes']} bytes\n")
#
#         f.write("\n【3.客户端验证开销】\n")
#         client_verify_total_compute = (stats['client_verification']['generate']['avg_compute'] + stats['client_verification']['verify']['avg_compute'])
#         client_verify_total_comm = (stats['client_verification']['generate']['avg_send'] + stats['client_verification']['verify']['avg_recv'])
#         f.write(f"计算开销: {client_verify_total_compute:.2f} ms\n")
#         f.write(f"通信开销: {client_verify_total_comm:.2f} bytes\n")
#
#         f.write("\n【4.服务器验证开销】\n")
#         server_verify_total_compute = (stats['server_verification']['prepare']['compute_time'] + stats['server_verification']['verify']['compute_time'])
#         server_verify_total_comm = (stats['server_verification']['prepare']['recv_bytes'] + stats['server_verification']['prepare']['send_bytes'])
#         f.write(f"计算开销: {server_verify_total_compute:.2f} ms\n")
#         f.write(f"通信开销: {server_verify_total_comm} bytes\n")
#
#         f.write("\n【5.准确率与损失值测试结果】\n")
#         f.write(f"准确率: {acc_test:.2f}%\n")
#         f.write(f"损失值: {loss_test:.4f}\n")
#
#         f.write("\n【6.实验配置】\n")
#         f.write(f"本地训练轮数: {args.local_ep}\n")
#         f.write(f"本地批量大小: {args.local_bs}\n")
#         f.write(f"学习率: {args.lr}\n")


# 2025.12.27.1
# def train(args, net_glob, dataset_train, dataset_test, dict_users, clients, servers, noise_mgr, layer_shapes):
#     # 初始化统计变量
#     stats = {
#         # 客户端解决掉线问题的开销
#         'client_dropout': {
#             'compensation': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'recv_bytes': 0,  # 总接收数据量(bytes)
#                 'avg_compute': 0.0,  # 平均计算时间(ms)
#                 'avg_recv': 0  # 平均接收数据量(bytes)
#             }
#         },
#         # 服务器解决掉线问题的开销
#         'server_dropout': {
#             'finalize': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'send_bytes': 0  # 总发送数据量(bytes)
#             }
#         },
#         # 客户端验证开销
#         'client_verification': {
#             'generate': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'send_bytes': 0,  # 总发送数据量(bytes)
#                 'avg_compute': 0.0,  # 平均计算时间(ms)
#                 'avg_send': 0  # 平均发送数据量(bytes)
#             },
#             'verify': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'recv_bytes': 0,  # 总接收数据量(bytes)
#                 'avg_compute': 0.0,  # 平均计算时间(ms)
#                 'avg_recv': 0  # 平均接收数据量(bytes)
#             }
#         },
#         # 服务器验证开销
#         'server_verification': {
#             'prepare': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'recv_bytes': 0,  # 总接收数据量(bytes)
#                 'send_bytes': 0  # 总发送数据量(bytes)
#             },
#             'verify': {
#                 'compute_time': 0.0  # 总计算时间(ms)
#             }
#         }
#     }
#
#     for epoch in range(args.epochs):
#         loguru.logger.info(f'\n=== Round {epoch + 1}/{args.epochs} ===')
#         BroadcastChannel().clear()
#
#         # 1. 随机选择部分客户端
#         selected_clients = sorted(clients.keys())[:args.num_users]
#         loguru.logger.info(f"Selected clients for this round: {selected_clients}")
#
#         # 2. 生成并分发λ值
#         lambda_data = noise_mgr.generate_round_noise(selected_clients)
#         args.lambda_0 = lambda_data['lambda_0']
#         args.lambda_1 = lambda_data['lambda_1']
#         # loguru.logger.info(f"Global λ values: λ0={args.lambda_0}, λ1={args.lambda_1}")
#
#         # 3. 本地训练（客户端自主生成掩码）
#         round_loss = []
#         trained_clients = []
#         broadcast_data = {}
#
#         # 统计客户端验证生成阶段
#         for idx in selected_clients:
#             try:
#                 # 准备数据
#                 clients[idx].prepare_local_data(dataset_train, dict_users[idx])
#
#                 # 第一步：本地训练
#                 loss, trained_params = clients[idx].local_training(copy.deepcopy(net_glob))
#
#                 # 第二步：添加掩码
#                 server_data = clients[idx].add_masks_to_params(trained_params)
#
#                 # 第三步：生成验证数据（统计计算时间和数据量）
#                 generate_start = time.time()
#                 client_broadcast = clients[idx].generate_verification_data(server_data)
#                 stats['client_verification']['generate']['compute_time'] += (time.time() - generate_start) * 1000  # 转换为毫秒
#                 verification_data_size = len(str(client_broadcast).encode('utf-8'))
#                 stats['client_verification']['generate']['send_bytes'] += verification_data_size
#
#                 # 保存结果
#                 trained_clients.append(idx)
#                 broadcast_data[idx] = {
#                     'client_id': idx,
#                     'layers': client_broadcast['layers'],
#                     'server1': server_data['server1'],
#                     'server2': server_data['server2']
#                 }
#                 loguru.logger.info(f'Client {idx}: training loss {float(loss):.4f}')
#
#             except Exception as e:
#                 loguru.logger.info(f"Client {idx} error: {str(e)}")
#                 continue
#
#         # 4. 模拟客户端掉线
#         num_drop = max(1, int(args.dropout_rate * len(trained_clients)))
#         dropout_clients = set(random.sample(trained_clients, num_drop))
#         submit_clients = [idx for idx in trained_clients if idx not in dropout_clients]
#
#         # 5. 服务器接收数据
#         valid_clients = []
#         for idx in submit_clients:
#             if not servers[0].receive_client_data(idx, broadcast_data[idx]['server1']):
#                 continue
#             if not servers[1].receive_client_data(idx, broadcast_data[idx]['server2']):
#                 continue
#             valid_clients.append(idx)
#
#         # 6. 服务器聚合验证
#         try:
#             # 6.1 执行聚合操作
#             s1_aggregated = servers[0].aggregate_params(valid_clients)
#             s2_aggregated = servers[1].aggregate_params(valid_clients)
#
#             # 保存聚合结果
#             servers[0].aggregated_result = {
#                 'params': s1_aggregated,
#                 'online_clients': len(valid_clients)
#             }
#             servers[1].aggregated_result = {
#                 'params': s2_aggregated,
#                 'online_clients': len(valid_clients)
#             }
#
#             # 6.2 统计服务器验证准备阶段
#             prepare_start = time.time()
#             s1_hashes, s1_sigs = servers[0].prepare_aggregation_proof(valid_clients, broadcast_data)
#             s2_hashes, s2_sigs = servers[1].prepare_aggregation_proof(valid_clients, broadcast_data)
#             stats['server_verification']['prepare']['compute_time'] += (time.time() - prepare_start) * 1000  # 转换为毫秒
#
#             # 统计服务器验证通信数据量
#             sigs_size = len(str(s1_sigs).encode('utf-8')) + len(str(s2_sigs).encode('utf-8'))
#             stats['server_verification']['prepare']['recv_bytes'] += verification_data_size * len(valid_clients)
#             stats['server_verification']['prepare']['send_bytes'] += sigs_size // 2
#
#             # 6.3 统计服务器验证阶段
#             verify_start = time.time()
#             s1_verification = servers[0].verify_aggregation(valid_clients, broadcast_data, s2_hashes, s2_sigs)
#             s2_verification = servers[1].verify_aggregation(valid_clients, broadcast_data, s1_hashes, s1_sigs)
#             stats['server_verification']['verify']['compute_time'] += (time.time() - verify_start) * 1000  # 转换为毫秒
#
#             dropped_clients = set(trained_clients) - set(valid_clients)
#
#             # 6.4 统计服务器解决掉线问题的计算时间和通信数据量
#             finalize_start = time.time()
#             s1_result = servers[0].finalize_aggregation(
#                 compensation_noise={},
#                 peer_signatures=s2_sigs,
#                 verification_passed=s1_verification,
#                 dropped_clients=dropped_clients
#             )
#             stats['server_dropout']['finalize']['compute_time'] += (time.time() - finalize_start) * 1000  # 转换为毫秒
#
#             # 统计服务器掉线处理通信数据量
#             dropped_info_size = 0
#             for client_id in dropped_clients:
#                 u_j1 = s1_result['dropped_clients_info'].get(client_id, 0)
#                 dropped_info_size += len(str(u_j1).encode('utf-8'))
#             stats['server_dropout']['finalize']['send_bytes'] += dropped_info_size * len(submit_clients)
#
#             s2_result = servers[1].finalize_aggregation(
#                 compensation_noise={},
#                 peer_signatures=s1_sigs,
#                 verification_passed=s2_verification,
#                 dropped_clients=dropped_clients
#             )
#
#             # 合并两个服务器的掉线客户端信息
#             dropped_info = {}
#             for client_id in dropped_clients:
#                 u_j1 = s1_result['dropped_clients_info'].get(client_id, 0)
#                 u_j2 = s2_result['dropped_clients_info'].get(client_id, 0)
#                 dropped_info[client_id] = (u_j1, u_j2)
#                 # 统计客户端解决掉线问题的通信数据量
#                 stats['client_dropout']['compensation']['recv_bytes'] += len(str(u_j1).encode('utf-8')) + len(
#                     str(u_j2).encode('utf-8'))
#
#             if not (s1_result.get('verification_passed', False) and
#                     s2_result.get('verification_passed', False)):
#                 loguru.logger.info("Aggregation verification failed, skipping this round")
#                 continue
#
#             # 7. 客户端验证并聚合
#             final_params = None
#             active_clients = len(submit_clients) if submit_clients else 1
#
#             # 统计客户端验证阶段
#             for idx in valid_clients:
#                 try:
#                     # 1. 验证
#                     verify_start = time.time()
#                     if not clients[idx].verify_server_data(s1_result, s2_result):
#                         loguru.logger.info(f"Client {idx} 验证失败")
#                         continue
#                     stats['client_verification']['verify']['compute_time'] += (
#                                                                                           time.time() - verify_start) * 1000  # 转换为毫秒
#                     stats['client_verification']['verify']['recv_bytes'] += len(str(s1_sigs).encode('utf-8')) + len(
#                         str(s2_sigs).encode('utf-8'))
#
#                     # 2. 计算掩码（统计客户端解决掉线问题的计算时间）
#                     comp_start = time.time()
#                     compensation = clients[idx].calculate_dropout_compensation(s1_result, dropped_info)
#                     stats['client_dropout']['compensation']['compute_time'] += (
#                                                                                            time.time() - comp_start) * 1000  # 转换为毫秒
#
#                     # 3. 聚合
#                     final_params = clients[idx].aggregate_params(
#                         s1_result, s2_result, compensation,
#                         s1_result['online_clients']
#                     )
#                     break
#
#                 except Exception as e:
#                     loguru.logger.info(f"Client {idx} 处理错误: {str(e)}")
#                     continue
#
#             if final_params is None:
#                 loguru.logger.info("No valid client updates in this round")
#                 continue
#
#             # 8. 更新全局模型
#             net_glob.load_state_dict(final_params)
#
#         except Exception as e:
#             loguru.logger.info(f"Server error: {str(e)}")
#             continue
#
#         # 9. 测试
#         net_glob.eval()
#         acc_train, loss_train = test_img(net_glob, dataset_train, args)
#         acc_test, loss_test = test_img(net_glob, dataset_test, args)
#         loguru.logger.info("Training accuracy: {:.2f}%, Training loss: {:.4f}".format(acc_train, loss_train))
#         loguru.logger.info("Testing accuracy: {:.2f}%, Testing loss: {:.4f}".format(acc_test, loss_test))
#
#     # 计算平均开销
#     num_clients = len(selected_clients) if selected_clients else 1
#     num_submit_clients = len(submit_clients) if submit_clients else 1
#     num_valid_clients = len(valid_clients) if valid_clients else 1
#     # print(f"num_submit_clients = {num_submit_clients}")
#     # print(f"num_valid_clients = {num_valid_clients}")
#
#     # 客户端解决掉线问题的平均开销
#     stats['client_dropout']['compensation']['avg_compute'] = stats['client_dropout']['compensation'][
#                                                                  'compute_time'] / num_submit_clients
#     stats['client_dropout']['compensation']['avg_recv'] = stats['client_dropout']['compensation']['recv_bytes']
#
#     # 客户端验证的平均开销
#     stats['client_verification']['generate']['avg_compute'] = stats['client_verification']['generate'][
#                                                                   'compute_time'] / num_clients
#     stats['client_verification']['generate']['avg_send'] = stats['client_verification']['generate'][
#                                                                'send_bytes'] / num_clients
#     stats['client_verification']['verify']['avg_compute'] = stats['client_verification']['verify'][
#                                                                 'compute_time'] / num_valid_clients
#     stats['client_verification']['verify']['avg_recv'] = stats['client_verification']['verify'][
#                                                              'recv_bytes'] / num_valid_clients
#
#     # 打印统计结果
#     loguru.logger.info("\n=== 计算和通信开销统计 ===")
#     loguru.logger.info("1. 客户端解决掉线问题开销:")
#     loguru.logger.info(f"  补偿计算阶段 - 总计算时间: {stats['client_dropout']['compensation']['compute_time']:.2f} ms")
#     loguru.logger.info(f"                平均计算时间: {stats['client_dropout']['compensation']['avg_compute']:.2f} ms")
#     loguru.logger.info(f"                总接收数据: {stats['client_dropout']['compensation']['recv_bytes']} bytes")
#     loguru.logger.info(f"                平均接收数据: {stats['client_dropout']['compensation']['avg_recv']:.2f} bytes")
#
#     loguru.logger.info("\n2. 服务器解决掉线问题开销:")
#     loguru.logger.info(f"  最终聚合阶段 - 总计算时间: {stats['server_dropout']['finalize']['compute_time']:.2f} ms")
#     loguru.logger.info(f"                总发送数据: {stats['server_dropout']['finalize']['send_bytes']} bytes")
#
#     loguru.logger.info("\n3. 客户端验证开销:")
#     loguru.logger.info(
#         f"  生成验证信息 - 总计算时间: {stats['client_verification']['generate']['compute_time']:.2f} ms")
#     loguru.logger.info(f"              平均计算时间: {stats['client_verification']['generate']['avg_compute']:.2f} ms")
#     loguru.logger.info(f"              总发送数据: {stats['client_verification']['generate']['send_bytes']} bytes")
#     loguru.logger.info(f"              平均发送数据: {stats['client_verification']['generate']['avg_send']:.2f} bytes")
#     loguru.logger.info(f"  验证阶段 - 总计算时间: {stats['client_verification']['verify']['compute_time']:.2f} ms")
#     loguru.logger.info(f"          平均计算时间: {stats['client_verification']['verify']['avg_compute']:.2f} ms")
#     loguru.logger.info(f"          总接收数据: {stats['client_verification']['verify']['recv_bytes']} bytes")
#     loguru.logger.info(f"          平均接收数据: {stats['client_verification']['verify']['avg_recv']:.2f} bytes")
#
#     loguru.logger.info("\n4. 服务器验证开销:")
#     loguru.logger.info(f"  准备阶段 - 总计算时间: {stats['server_verification']['prepare']['compute_time']:.2f} ms")
#     loguru.logger.info(f"          总接收数据: {stats['server_verification']['prepare']['recv_bytes']} bytes")
#     loguru.logger.info(f"          总发送数据: {stats['server_verification']['prepare']['send_bytes']} bytes")
#     loguru.logger.info(f"  验证阶段 - 总计算时间: {stats['server_verification']['verify']['compute_time']:.2f} ms")
#
#     # 保存结果到文件
#     save_dir = os.path.join(os.getcwd(), 'save')
#     os.makedirs(save_dir, exist_ok=True)
#
#     filename = f"fed_{args.model}_{args.dataset}_{args.dropout_rate}_{args.num_users}_{args.epochs}_{args.exp_id}.txt"
#     with open(os.path.join(save_dir, filename), 'w') as f:
#         f.write("\n【1.客户端掉线处理开销】\n")
#         f.write(f"计算开销: {stats['client_dropout']['compensation']['avg_compute']:.2f} ms\n")
#         f.write(f"通信开销: {stats['client_dropout']['compensation']['avg_recv']:.2f} bytes\n")
#
#         f.write("\n【2.服务器掉线处理开销】\n")
#         f.write(f"计算开销: {stats['server_dropout']['finalize']['compute_time']:.2f} ms\n")
#         f.write(f"通信开销: {stats['server_dropout']['finalize']['send_bytes']} bytes\n")
#
#         f.write("\n【3.客户端验证开销】\n")
#         client_verify_total_compute = (
#                     stats['client_verification']['generate']['avg_compute'] + stats['client_verification']['verify'][
#                 'avg_compute'])
#         client_verify_total_comm = (
#                     stats['client_verification']['generate']['avg_send'] + stats['client_verification']['verify'][
#                 'avg_recv'])
#         f.write(f"计算开销: {client_verify_total_compute:.2f} ms\n")
#         f.write(f"通信开销: {client_verify_total_comm:.2f} bytes\n")
#
#         f.write("\n【4.服务器验证开销】\n")
#         server_verify_total_compute = (
#                     stats['server_verification']['prepare']['compute_time'] + stats['server_verification']['verify'][
#                 'compute_time'])
#         server_verify_total_comm = (
#                     stats['server_verification']['prepare']['recv_bytes'] + stats['server_verification']['prepare'][
#                 'send_bytes'])
#         f.write(f"计算开销: {server_verify_total_compute:.2f} ms\n")
#         f.write(f"通信开销: {server_verify_total_comm} bytes\n")
#
#         f.write("\n【5.准确率与损失值测试结果】\n")
#         f.write(f"准确率: {acc_test:.2f}%\n")
#         f.write(f"损失值: {loss_test:.4f}\n")
#
#         f.write("\n【6.实验配置】\n")
#         f.write(f"本地训练轮数: {args.local_ep}\n")
#         f.write(f"本地批量大小: {args.local_bs}\n")
#         f.write(f"学习率: {args.lr}\n")


# 2025.12.27.2
# def train(args, net_glob, dataset_train, dataset_test, dict_users, clients, servers, noise_mgr, layer_shapes):
#     # 初始化统计变量
#     stats = {
#         # 客户端解决掉线问题的开销
#         'client_dropout': {
#             'compensation': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'recv_bytes': 0,  # 总接收数据量(bytes)
#                 'avg_compute': 0.0,  # 平均计算时间(ms)
#                 'avg_recv': 0  # 平均接收数据量(bytes)
#             }
#         },
#         # 服务器解决掉线问题的开销
#         'server_dropout': {
#             'finalize': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'send_bytes': 0  # 总发送数据量(bytes)
#             }
#         },
#         # 客户端验证开销
#         'client_verification': {
#             'generate': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'send_bytes': 0,  # 总发送数据量(bytes)
#                 'avg_compute': 0.0,  # 平均计算时间(ms)
#                 'avg_send': 0  # 平均发送数据量(bytes)
#             },
#             'verify': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'recv_bytes': 0,  # 总接收数据量(bytes)
#                 'avg_compute': 0.0,  # 平均计算时间(ms)
#                 'avg_recv': 0  # 平均接收数据量(bytes)
#             }
#         },
#         # 服务器验证开销
#         'server_verification': {
#             'prepare': {
#                 'compute_time': 0.0,  # 总计算时间(ms)
#                 'recv_bytes': 0,  # 总接收数据量(bytes)
#                 'send_bytes': 0  # 总发送数据量(bytes)
#             },
#             'verify': {
#                 'compute_time': 0.0  # 总计算时间(ms)
#             }
#         }
#     }
#
#     for epoch in range(args.epochs):
#         loguru.logger.info(f'\n=== Round {epoch + 1}/{args.epochs} ===')
#         BroadcastChannel().clear()
#
#         # 1. 随机选择部分客户端
#         selected_clients = sorted(clients.keys())[:args.num_users]
#         loguru.logger.info(f"Selected clients for this round: {selected_clients}")
#
#         # 2. 生成并分发λ值
#         lambda_data = noise_mgr.generate_round_noise(selected_clients)
#         args.lambda_0 = lambda_data['lambda_0']
#         args.lambda_1 = lambda_data['lambda_1']
#         # loguru.logger.info(f"Global λ values: λ0={args.lambda_0}, λ1={args.lambda_1}")
#
#         # 3. 本地训练（客户端自主生成掩码）
#         round_loss = []
#         trained_clients = []
#         broadcast_data = {}
#
#         # 统计客户端验证生成阶段
#         for idx in selected_clients:
#             try:
#                 # 准备数据
#                 clients[idx].prepare_local_data(dataset_train, dict_users[idx])
#
#                 # 第一步：本地训练
#                 loss, trained_params = clients[idx].local_training(copy.deepcopy(net_glob))
#
#                 # 第二步：添加掩码
#                 server_data = clients[idx].add_masks_to_params(trained_params)
#
#                 # 第三步：生成验证数据（统计计算时间和数据量）
#                 generate_start = time.time()
#                 client_broadcast = clients[idx].generate_verification_data(server_data)
#                 stats['client_verification']['generate']['compute_time'] += (
#                                                                                         time.time() - generate_start) * 1000  # 转换为毫秒
#                 verification_data_size = len(str(client_broadcast).encode('utf-8'))
#                 stats['client_verification']['generate']['send_bytes'] += verification_data_size
#
#                 # 保存结果
#                 trained_clients.append(idx)
#                 broadcast_data[idx] = {
#                     'client_id': idx,
#                     'layers': client_broadcast['layers'],
#                     'server1': server_data['server1'],
#                     'server2': server_data['server2']
#                 }
#                 loguru.logger.info(f'Client {idx}: training loss {float(loss):.4f}')
#
#             except Exception as e:
#                 loguru.logger.info(f"Client {idx} error: {str(e)}")
#                 continue
#
#         # 4. 模拟客户端掉线
#         num_drop = max(1, int(args.dropout_rate * len(trained_clients)))
#         dropout_clients = set(random.sample(trained_clients, num_drop))
#         submit_clients = [idx for idx in trained_clients if idx not in dropout_clients]
#
#         # 5. 服务器接收数据
#         valid_clients = []
#         for idx in submit_clients:
#             if not servers[0].receive_client_data(idx, broadcast_data[idx]['server1']):
#                 continue
#             if not servers[1].receive_client_data(idx, broadcast_data[idx]['server2']):
#                 continue
#             valid_clients.append(idx)
#
#         # 6. 服务器聚合验证
#         try:
#             # 6.1 执行聚合操作（统计聚合计算时间）
#             aggregate_start = time.time()
#             s1_aggregated = servers[0].aggregate_params(valid_clients)
#             s2_aggregated = servers[1].aggregate_params(valid_clients)
#             aggregate_time = (time.time() - aggregate_start) * 1000  # 转换为毫秒
#
#             # 保存聚合结果
#             servers[0].aggregated_result = {
#                 'params': s1_aggregated,
#                 'online_clients': len(valid_clients)
#             }
#             servers[1].aggregated_result = {
#                 'params': s2_aggregated,
#                 'online_clients': len(valid_clients)
#             }
#
#             # 6.2 统计服务器验证准备阶段
#             prepare_start = time.time()
#             s1_hashes, s1_sigs = servers[0].prepare_aggregation_proof(valid_clients, broadcast_data)
#             s2_hashes, s2_sigs = servers[1].prepare_aggregation_proof(valid_clients, broadcast_data)
#             stats['server_verification']['prepare']['compute_time'] += (time.time() - prepare_start) * 1000  # 转换为毫秒
#
#             # 统计服务器验证通信数据量
#             sigs_size = len(str(s1_sigs).encode('utf-8')) + len(str(s2_sigs).encode('utf-8'))
#             stats['server_verification']['prepare']['recv_bytes'] += verification_data_size * len(valid_clients)
#             stats['server_verification']['prepare']['send_bytes'] += sigs_size // 2
#
#             # 6.3 统计服务器验证阶段
#             verify_start = time.time()
#             s1_verification = servers[0].verify_aggregation(valid_clients, broadcast_data, s2_hashes, s2_sigs)
#             s2_verification = servers[1].verify_aggregation(valid_clients, broadcast_data, s1_hashes, s1_sigs)
#             stats['server_verification']['verify']['compute_time'] += (time.time() - verify_start) * 1000  # 转换为毫秒
#
#             dropped_clients = set(trained_clients) - set(valid_clients)
#
#             # 6.4 统计服务器解决掉线问题的计算时间和通信数据量
#             finalize_start = time.time()
#             s1_result = servers[0].finalize_aggregation(
#                 compensation_noise={},
#                 peer_signatures=s2_sigs,
#                 verification_passed=s1_verification,
#                 dropped_clients=dropped_clients
#             )
#             finalize_time = (time.time() - finalize_start) * 1000  # 转换为毫秒
#
#             # 统计服务器解决掉线问题的总计算时间（聚合时间 + finalize时间）
#             stats['server_dropout']['finalize']['compute_time'] += (aggregate_time / 2) + finalize_time
#
#             # 统计服务器掉线处理通信数据量（单个服务器发送给单个客户端的数据量）
#             s1_result_size = len(str(s1_result).encode('utf-8'))
#             stats['server_dropout']['finalize']['send_bytes'] += s1_result_size
#
#             s2_result = servers[1].finalize_aggregation(
#                 compensation_noise={},
#                 peer_signatures=s1_sigs,
#                 verification_passed=s2_verification,
#                 dropped_clients=dropped_clients
#             )
#
#             # 合并两个服务器的掉线客户端信息
#             dropped_info = {}
#             for client_id in dropped_clients:
#                 u_j1 = s1_result['dropped_clients_info'].get(client_id, 0)
#                 u_j2 = s2_result['dropped_clients_info'].get(client_id, 0)
#                 dropped_info[client_id] = (u_j1, u_j2)
#
#             if not (s1_result.get('verification_passed', False) and
#                     s2_result.get('verification_passed', False)):
#                 loguru.logger.info("Aggregation verification failed, skipping this round")
#                 continue
#
#             # 7. 客户端验证并聚合
#             final_params = None
#             active_clients = len(submit_clients) if submit_clients else 1
#
#             # 统计客户端验证阶段
#             for idx in valid_clients:
#                 try:
#                     # 1. 验证
#                     verify_start = time.time()
#                     if not clients[idx].verify_server_data(s1_result, s2_result):
#                         loguru.logger.info(f"Client {idx} 验证失败")
#                         continue
#                     stats['client_verification']['verify']['compute_time'] += (
#                                                                                           time.time() - verify_start) * 1000  # 转换为毫秒
#                     stats['client_verification']['verify']['recv_bytes'] += len(str(s1_sigs).encode('utf-8')) + len(
#                         str(s2_sigs).encode('utf-8'))
#
#                     # 2. 计算掩码和聚合（统计客户端解决掉线问题的计算时间）
#                     comp_start = time.time()
#                     compensation = clients[idx].calculate_dropout_compensation(s1_result, dropped_info)
#
#                     # 统计客户端接收数据量（s1_result和s2_result的总和）
#                     s1_result_size_per_client = len(str(s1_result).encode('utf-8'))
#                     s2_result_size_per_client = len(str(s2_result).encode('utf-8'))
#                     stats['client_dropout']['compensation'][
#                         'recv_bytes'] += s1_result_size_per_client + s2_result_size_per_client
#
#                     # 3. 聚合
#                     final_params = clients[idx].aggregate_params(
#                         s1_result, s2_result, compensation,
#                         s1_result['online_clients']
#                     )
#
#                     # 统计总计算时间（计算掩码 + 聚合）
#                     stats['client_dropout']['compensation']['compute_time'] += (
#                                                                                            time.time() - comp_start) * 1000  # 转换为毫秒
#
#                     break
#
#                 except Exception as e:
#                     loguru.logger.info(f"Client {idx} 处理错误: {str(e)}")
#                     continue
#
#             if final_params is None:
#                 loguru.logger.info("No valid client updates in this round")
#                 continue
#
#             # 8. 更新全局模型
#             net_glob.load_state_dict(final_params)
#
#         except Exception as e:
#             loguru.logger.info(f"Server error: {str(e)}")
#             continue
#
#         # 9. 测试
#         net_glob.eval()
#         acc_train, loss_train = test_img(net_glob, dataset_train, args)
#         acc_test, loss_test = test_img(net_glob, dataset_test, args)
#         loguru.logger.info("Training accuracy: {:.2f}%, Training loss: {:.4f}".format(acc_train, loss_train))
#         loguru.logger.info("Testing accuracy: {:.2f}%, Testing loss: {:.4f}".format(acc_test, loss_test))
#
#     # 计算平均开销
#     num_clients = len(selected_clients) if selected_clients else 1
#     num_submit_clients = len(submit_clients) if submit_clients else 1
#     num_valid_clients = len(valid_clients) if valid_clients else 1
#     # print(f"num_submit_clients = {num_submit_clients}")
#     # print(f"num_valid_clients = {num_valid_clients}")
#
#     # 客户端解决掉线问题的平均开销
#     stats['client_dropout']['compensation']['avg_compute'] = stats['client_dropout']['compensation'][
#                                                                  'compute_time'] / num_submit_clients
#     stats['client_dropout']['compensation']['avg_recv'] = stats['client_dropout']['compensation'][
#                                                               'recv_bytes'] / num_submit_clients
#
#     # 客户端验证的平均开销
#     stats['client_verification']['generate']['avg_compute'] = stats['client_verification']['generate'][
#                                                                   'compute_time'] / num_clients
#     stats['client_verification']['generate']['avg_send'] = stats['client_verification']['generate'][
#                                                                'send_bytes'] / num_clients
#     stats['client_verification']['verify']['avg_compute'] = stats['client_verification']['verify'][
#                                                                 'compute_time'] / num_valid_clients
#     stats['client_verification']['verify']['avg_recv'] = stats['client_verification']['verify'][
#                                                              'recv_bytes'] / num_valid_clients
#
#     # 打印统计结果
#     loguru.logger.info("\n=== 计算和通信开销统计 ===")
#     loguru.logger.info("1. 客户端解决掉线问题开销:")
#     loguru.logger.info(f"  补偿计算阶段 - 总计算时间: {stats['client_dropout']['compensation']['compute_time']:.2f} ms")
#     loguru.logger.info(f"                平均计算时间: {stats['client_dropout']['compensation']['avg_compute']:.2f} ms")
#     loguru.logger.info(f"                总接收数据: {stats['client_dropout']['compensation']['recv_bytes']} bytes")
#     loguru.logger.info(f"                平均接收数据: {stats['client_dropout']['compensation']['avg_recv']:.2f} bytes")
#
#     loguru.logger.info("\n2. 服务器解决掉线问题开销:")
#     loguru.logger.info(f"  最终聚合阶段 - 总计算时间: {stats['server_dropout']['finalize']['compute_time']:.2f} ms")
#     loguru.logger.info(f"                总发送数据: {stats['server_dropout']['finalize']['send_bytes']} bytes")
#
#     loguru.logger.info("\n3. 客户端验证开销:")
#     loguru.logger.info(
#         f"  生成验证信息 - 总计算时间: {stats['client_verification']['generate']['compute_time']:.2f} ms")
#     loguru.logger.info(f"              平均计算时间: {stats['client_verification']['generate']['avg_compute']:.2f} ms")
#     loguru.logger.info(f"              总发送数据: {stats['client_verification']['generate']['send_bytes']} bytes")
#     loguru.logger.info(f"              平均发送数据: {stats['client_verification']['generate']['avg_send']:.2f} bytes")
#     loguru.logger.info(f"  验证阶段 - 总计算时间: {stats['client_verification']['verify']['compute_time']:.2f} ms")
#     loguru.logger.info(f"          平均计算时间: {stats['client_verification']['verify']['avg_compute']:.2f} ms")
#     loguru.logger.info(f"          总接收数据: {stats['client_verification']['verify']['recv_bytes']} bytes")
#     loguru.logger.info(f"          平均接收数据: {stats['client_verification']['verify']['avg_recv']:.2f} bytes")
#
#     loguru.logger.info("\n4. 服务器验证开销:")
#     loguru.logger.info(f"  准备阶段 - 总计算时间: {stats['server_verification']['prepare']['compute_time']:.2f} ms")
#     loguru.logger.info(f"          总接收数据: {stats['server_verification']['prepare']['recv_bytes']} bytes")
#     loguru.logger.info(f"          总发送数据: {stats['server_verification']['prepare']['send_bytes']} bytes")
#     loguru.logger.info(f"  验证阶段 - 总计算时间: {stats['server_verification']['verify']['compute_time']:.2f} ms")
#
#     # 保存结果到文件
#     save_dir = os.path.join(os.getcwd(), 'save')
#     os.makedirs(save_dir, exist_ok=True)
#
#     filename = f"fed_{args.model}_{args.dataset}_{args.dropout_rate}_{args.num_users}_{args.epochs}_{args.exp_id}.txt"
#     with open(os.path.join(save_dir, filename), 'w') as f:
#         f.write("\n【1.客户端掉线处理开销】\n")
#         f.write(f"计算开销: {stats['client_dropout']['compensation']['avg_compute']:.2f} ms\n")
#         f.write(f"通信开销: {stats['client_dropout']['compensation']['avg_recv']:.2f} bytes\n")
#
#         f.write("\n【2.服务器掉线处理开销】\n")
#         f.write(f"计算开销: {stats['server_dropout']['finalize']['compute_time']:.2f} ms\n")
#         f.write(f"通信开销: {stats['server_dropout']['finalize']['send_bytes']} bytes\n")
#
#         f.write("\n【3.客户端验证开销】\n")
#         client_verify_total_compute = (
#                     stats['client_verification']['generate']['avg_compute'] + stats['client_verification']['verify'][
#                 'avg_compute'])
#         client_verify_total_comm = (
#                     stats['client_verification']['generate']['avg_send'] + stats['client_verification']['verify'][
#                 'avg_recv'])
#         f.write(f"计算开销: {client_verify_total_compute:.2f} ms\n")
#         f.write(f"通信开销: {client_verify_total_comm:.2f} bytes\n")
#
#         f.write("\n【4.服务器验证开销】\n")
#         server_verify_total_compute = (
#                     stats['server_verification']['prepare']['compute_time'] + stats['server_verification']['verify'][
#                 'compute_time'])
#         server_verify_total_comm = (
#                     stats['server_verification']['prepare']['recv_bytes'] + stats['server_verification']['prepare'][
#                 'send_bytes'])
#         f.write(f"计算开销: {server_verify_total_compute:.2f} ms\n")
#         f.write(f"通信开销: {server_verify_total_comm} bytes\n")
#
#         f.write("\n【5.准确率与损失值测试结果】\n")
#         f.write(f"准确率: {acc_test:.2f}%\n")
#         f.write(f"损失值: {loss_test:.4f}\n")
#
#         f.write("\n【6.实验配置】\n")
#         f.write(f"本地训练轮数: {args.local_ep}\n")
#         f.write(f"本地批量大小: {args.local_bs}\n")
#         f.write(f"学习率: {args.lr}\n")


#2025.12.27.3
# def train(args, net_glob, dataset_train, dataset_test, dict_users, clients, servers, noise_mgr, layer_shapes):
#     # 初始化统计变量
#     stats = {
#         'client': {
#             'compute': {
#                 'add_masks': 0.0,  # 添加掩码计算开销(ms)
#                 'generate_verification': 0.0,  # 生成验证信息计算开销(ms)
#                 'verify_server_data': 0.0,  # 验证服务器数据计算开销(ms)
#                 'calculate_compensation': 0.0,  # 计算补偿计算开销(ms)
#                 'aggregate_params': 0.0,  # 聚合参数计算开销(ms)
#                 'total': 0.0  # 单个客户端总计算开销(ms)
#             },
#             'communication': {
#                 'broadcast_verification': 0,  # 广播验证数据量(bytes)
#                 'upload_server_data': 0,  # 上传服务器数据量(bytes)
#                 'download_server_result': 0,  # 下载服务器结果数据量(bytes)
#                 'total': 0  # 单个客户端总通信开销(bytes)
#             }
#         },
#         'server': {
#             'compute': {
#                 'aggregate_params': 0.0,  # 聚合参数计算开销(ms)
#                 'prepare_proof': 0.0,  # 准备验证证明计算开销(ms)
#                 'verify_aggregation': 0.0,  # 验证聚合计算开销(ms)
#                 'finalize_aggregation': 0.0,  # 掉线客户端匿名编号份额计算开销(ms)
#                 'total': 0.0  # 单个服务器总计算开销(ms)
#             },
#             'communication': {
#                 'receive_client_data': 0,  # 接收客户端数据量(bytes)
#                 'receive_broadcast': 0,  # 接收客户端广播验证数据量(bytes)
#                 'broadcast_verification': 0,  # 相互验证数据的数据量(bytes)
#                 'send_final_result': 0,  # 发送最终结果数据量(bytes)
#                 'total': 0  # 单个服务器总通信开销(bytes)
#             }
#         },
#         'protocol': {
#             'compute': 0.0,  # 协议总计算开销(单个客户端+单个服务器)
#             'communication': 0  # 协议总通信开销(单个客户端+单个服务器)
#         }
#     }
#
#     for epoch in range(args.epochs):
#         loguru.logger.info(f'\n=== Round {epoch + 1}/{args.epochs} ===')
#         BroadcastChannel().clear()
#
#         # 1. 随机选择部分客户端
#         selected_clients = sorted(clients.keys())[:args.num_users]
#         loguru.logger.info(f"Selected clients for this round: {selected_clients}")
#
#         # 2. 生成并分发λ值
#         lambda_data = noise_mgr.generate_round_noise(selected_clients)
#         args.lambda_0 = lambda_data['lambda_0']
#         args.lambda_1 = lambda_data['lambda_1']
#         # loguru.logger.info(f"Global λ values: λ0={args.lambda_0}, λ1={args.lambda_1}")
#
#         # 3. 本地训练（客户端自主生成掩码）
#         round_loss = []
#         trained_clients = []
#         broadcast_data = {}
#
#         # 统计客户端计算和通信开销
#         for idx in selected_clients:
#             try:
#                 # 准备数据
#                 clients[idx].prepare_local_data(dataset_train, dict_users[idx])
#
#                 # 第一步：本地训练
#                 loss, trained_params = clients[idx].local_training(copy.deepcopy(net_glob))
#
#                 # 第二步：添加掩码（统计计算开销）
#                 add_masks_start = time.time()
#                 server_data = clients[idx].add_masks_to_params(trained_params)
#                 stats['client']['compute']['add_masks'] += (time.time() - add_masks_start) * 1000
#
#                 # 统计上传到服务器的数据量
#                 server_data_size = len(str(server_data).encode('utf-8'))
#                 stats['client']['communication']['upload_server_data'] += server_data_size
#
#                 # 第三步：生成验证数据（统计计算开销和通信开销）
#                 generate_start = time.time()
#                 client_broadcast = clients[idx].generate_verification_data(server_data)
#                 stats['client']['compute']['generate_verification'] += (time.time() - generate_start) * 1000
#
#                 # 统计广播验证数据量
#                 broadcast_size = len(str(client_broadcast).encode('utf-8'))
#                 stats['client']['communication']['broadcast_verification'] += broadcast_size
#
#                 # 保存结果
#                 trained_clients.append(idx)
#                 broadcast_data[idx] = {
#                     'client_id': idx,
#                     'layers': client_broadcast['layers'],
#                     'server1': server_data['server1'],
#                     'server2': server_data['server2']
#                 }
#                 loguru.logger.info(f'Client {idx}: training loss {float(loss):.4f}')
#
#             except Exception as e:
#                 loguru.logger.info(f"Client {idx} error: {str(e)}")
#                 continue
#
#         # 4. 模拟客户端掉线
#         num_drop = max(1, int(args.dropout_rate * len(trained_clients)))
#         dropout_clients = set(random.sample(trained_clients, num_drop))
#         submit_clients = [idx for idx in trained_clients if idx not in dropout_clients]
#
#         # 5. 服务器接收数据
#         valid_clients = []
#         # 统计服务器接收数据量
#         for idx in submit_clients:
#             if not servers[0].receive_client_data(idx, broadcast_data[idx]['server1']):
#                 continue
#             if not servers[1].receive_client_data(idx, broadcast_data[idx]['server2']):
#                 continue
#             valid_clients.append(idx)
#             # 统计单个服务器接收的数据量
#             stats['server']['communication']['receive_client_data'] += len(
#                 str(broadcast_data[idx]['server1']).encode('utf-8'))
#
#         # 6. 服务器聚合验证
#         try:
#             # 6.1 执行聚合操作（统计聚合计算开销）
#             aggregate_start = time.time()
#             s1_aggregated = servers[0].aggregate_params(valid_clients)
#             aggregate_time = (time.time() - aggregate_start) * 1000
#             stats['server']['compute']['aggregate_params'] += aggregate_time
#
#             s2_aggregated = servers[1].aggregate_params(valid_clients)
#
#             # 保存聚合结果
#             servers[0].aggregated_result = {
#                 'params': s1_aggregated,
#                 'online_clients': len(valid_clients)
#             }
#             servers[1].aggregated_result = {
#                 'params': s2_aggregated,
#                 'online_clients': len(valid_clients)
#             }
#
#             # 6.2 服务器验证准备阶段（统计计算开销）
#             prepare_start = time.time()
#             s1_hashes, s1_sigs = servers[0].prepare_aggregation_proof(valid_clients, broadcast_data)
#             stats['server']['compute']['prepare_proof'] += (time.time() - prepare_start) * 1000
#
#             s2_hashes, s2_sigs = servers[1].prepare_aggregation_proof(valid_clients, broadcast_data)
#
#             # 统计单个服务器广播验证数据量（hashes + signatures）
#             s1_hashes_size = len(str(s1_hashes).encode('utf-8'))
#             s1_sigs_size = len(str(s1_sigs).encode('utf-8'))
#             stats['server']['communication']['broadcast_verification'] += (s1_hashes_size + s1_sigs_size)
#
#             # 6.3 服务器验证阶段（统计计算开销）
#             verify_start = time.time()
#             s1_verification = servers[0].verify_aggregation(valid_clients, broadcast_data, s2_hashes, s2_sigs)
#             stats['server']['compute']['verify_aggregation'] += (time.time() - verify_start) * 1000
#
#             s2_verification = servers[1].verify_aggregation(valid_clients, broadcast_data, s1_hashes, s1_sigs)
#
#             dropped_clients = set(trained_clients) - set(valid_clients)
#
#             # 6.4 服务器最终聚合阶段（统计计算开销和通信开销）
#             finalize_start = time.time()
#             s1_result = servers[0].finalize_aggregation(
#                 compensation_noise={},
#                 peer_signatures=s2_sigs,
#                 verification_passed=s1_verification,
#                 dropped_clients=dropped_clients
#             )
#             finalize_time = (time.time() - finalize_start) * 1000
#             stats['server']['compute']['finalize_aggregation'] += finalize_time
#
#             # 统计服务器发送最终结果数据量
#             s1_result_size = len(str(s1_result).encode('utf-8'))
#             stats['server']['communication']['send_final_result'] += s1_result_size
#
#             s2_result = servers[1].finalize_aggregation(
#                 compensation_noise={},
#                 peer_signatures=s1_sigs,
#                 verification_passed=s2_verification,
#                 dropped_clients=dropped_clients
#             )
#
#             # 合并两个服务器的掉线客户端信息
#             dropped_info = {}
#             for client_id in dropped_clients:
#                 u_j1 = s1_result['dropped_clients_info'].get(client_id, 0)
#                 u_j2 = s2_result['dropped_clients_info'].get(client_id, 0)
#                 dropped_info[client_id] = (u_j1, u_j2)
#
#             if not (s1_result.get('verification_passed', False) and
#                     s2_result.get('verification_passed', False)):
#                 loguru.logger.info("Aggregation verification failed, skipping this round")
#                 continue
#
#             # 7. 客户端验证并聚合
#             final_params = None
#             active_clients = len(submit_clients) if submit_clients else 1
#
#             # 统计客户端验证阶段开销
#             for idx in valid_clients:
#                 try:
#                     # 1. 验证服务器数据
#                     verify_start = time.time()
#                     if not clients[idx].verify_server_data(s1_result, s2_result):
#                         loguru.logger.info(f"Client {idx} 验证失败")
#                         continue
#                     verify_time = (time.time() - verify_start) * 1000
#                     stats['client']['compute']['verify_server_data'] += verify_time
#
#                     # 2. 计算补偿
#                     comp_start = time.time()
#                     compensation = clients[idx].calculate_dropout_compensation(s1_result, dropped_info)
#                     comp_time = (time.time() - comp_start) * 1000
#                     stats['client']['compute']['calculate_compensation'] += comp_time
#
#                     # 统计客户端接收服务器结果数据量
#                     s1_result_size_per_client = len(str(s1_result).encode('utf-8'))
#                     s2_result_size_per_client = len(str(s2_result).encode('utf-8'))
#                     stats['client']['communication'][
#                         'download_server_result'] += s1_result_size_per_client + s2_result_size_per_client
#
#                     # 3. 聚合参数
#                     aggregate_start = time.time()
#                     final_params = clients[idx].aggregate_params(
#                         s1_result, s2_result, compensation,
#                         s1_result['online_clients']
#                     )
#                     aggregate_time = (time.time() - aggregate_start) * 1000
#                     stats['client']['compute']['aggregate_params'] += aggregate_time
#
#                     break
#
#                 except Exception as e:
#                     loguru.logger.info(f"Client {idx} 处理错误: {str(e)}")
#                     continue
#
#             if final_params is None:
#                 loguru.logger.info("No valid client updates in this round")
#                 continue
#
#             # 8. 更新全局模型
#             net_glob.load_state_dict(final_params)
#
#         except Exception as e:
#             loguru.logger.info(f"Server error: {str(e)}")
#             continue
#
#         # 9. 测试
#         net_glob.eval()
#         acc_train, loss_train = test_img(net_glob, dataset_train, args)
#         acc_test, loss_test = test_img(net_glob, dataset_test, args)
#         loguru.logger.info("Training accuracy: {:.2f}%, Training loss: {:.4f}".format(acc_train, loss_train))
#         loguru.logger.info("Testing accuracy: {:.2f}%, Testing loss: {:.4f}".format(acc_test, loss_test))
#
#     # 计算平均值（只跑一轮，不需要除以轮数）
#     num_selected = len(selected_clients) if selected_clients else 1
#     num_valid = len(valid_clients) if valid_clients else 1
#
#     # 客户端平均开销
#     stats['client']['compute']['add_masks'] /= num_selected
#     stats['client']['compute']['generate_verification'] /= num_selected
#     stats['client']['compute']['verify_server_data'] /= num_valid
#     stats['client']['compute']['calculate_compensation'] /= num_valid
#     stats['client']['compute']['aggregate_params'] /= num_valid
#     stats['client']['compute']['total'] = (stats['client']['compute']['add_masks'] +
#                                            stats['client']['compute']['generate_verification'] +
#                                            stats['client']['compute']['verify_server_data'] +
#                                            stats['client']['compute']['calculate_compensation'] +
#                                            stats['client']['compute']['aggregate_params'])
#
#     stats['client']['communication']['broadcast_verification'] /= num_selected
#     stats['client']['communication']['upload_server_data'] /= num_selected
#     stats['client']['communication']['download_server_result'] /= num_valid
#     stats['client']['communication']['total'] = (stats['client']['communication']['broadcast_verification'] +
#                                                  stats['client']['communication']['upload_server_data'] +
#                                                  stats['client']['communication']['download_server_result'])
#
#     # 服务器平均开销（单个服务器）
#     # 服务器接收客户端广播验证数据量 = 单个客户端广播数据量 × 有效客户端数量
#     stats['server']['communication']['receive_broadcast'] = stats['client']['communication'][
#                                                                 'broadcast_verification'] * num_valid
#     # 服务器发送最终结果给所有有效客户端的通信总量
#     send_final_result_to_all = stats['server']['communication']['send_final_result'] * num_valid
#
#     stats['server']['communication']['total'] = (stats['server']['communication']['receive_client_data'] +
#                                                  stats['server']['communication']['receive_broadcast'] +
#                                                  stats['server']['communication']['broadcast_verification'] +
#                                                  send_final_result_to_all)
#
#     stats['server']['compute']['total'] = (stats['server']['compute']['aggregate_params'] +
#                                            stats['server']['compute']['prepare_proof'] +
#                                            stats['server']['compute']['verify_aggregation'] +
#                                            stats['server']['compute']['finalize_aggregation'])
#
#     # 协议总开销
#     # 计算开销：单个客户端 + 单个服务器
#     stats['protocol']['compute'] = stats['client']['compute']['total'] + stats['server']['compute']['total']
#
#     # 通信开销：所有客户端 + 所有服务器
#     all_clients_communication = (
#             stats['client']['communication']['broadcast_verification'] * num_selected +  # 所有客户端广播总量
#             stats['client']['communication']['upload_server_data'] * num_selected +  # 所有客户端上传总量
#             stats['client']['communication']['download_server_result'] * num_valid  # 所有客户端下载总量
#     )
#     all_servers_communication = stats['server']['communication']['total'] * 2  # 2个服务器总通信
#     stats['protocol']['communication'] = all_clients_communication + all_servers_communication
#
#     # 打印统计结果
#     loguru.logger.info("\n=== 计算和通信开销统计 ===")
#
#     loguru.logger.info("\n1. 单个客户端计算开销:")
#     loguru.logger.info(f"  添加掩码计算开销: {stats['client']['compute']['add_masks']:.2f} ms")
#     loguru.logger.info(f"  生成验证信息计算开销: {stats['client']['compute']['generate_verification']:.2f} ms")
#     loguru.logger.info(f"  验证服务器数据计算开销: {stats['client']['compute']['verify_server_data']:.2f} ms")
#     loguru.logger.info(f"  计算补偿计算开销: {stats['client']['compute']['calculate_compensation']:.2f} ms")
#     loguru.logger.info(f"  聚合参数计算开销: {stats['client']['compute']['aggregate_params']:.2f} ms")
#     loguru.logger.info(f"  单个客户端总计算开销: {stats['client']['compute']['total']:.2f} ms")
#
#     loguru.logger.info("\n2. 单个服务器计算开销:")
#     loguru.logger.info(f"  聚合参数计算开销: {stats['server']['compute']['aggregate_params']:.2f} ms")
#     loguru.logger.info(f"  准备验证证明计算开销: {stats['server']['compute']['prepare_proof']:.2f} ms")
#     loguru.logger.info(f"  验证聚合计算开销: {stats['server']['compute']['verify_aggregation']:.2f} ms")
#     loguru.logger.info(f"  掉线客户端匿名编号份额计算开销: {stats['server']['compute']['finalize_aggregation']:.2f} ms")
#     loguru.logger.info(f"  单个服务器总计算开销: {stats['server']['compute']['total']:.2f} ms")
#
#     loguru.logger.info(f"\n3. 协议运行计算开销: {stats['protocol']['compute']:.2f} ms")
#
#     loguru.logger.info("\n4. 单个客户端通信开销:")
#     loguru.logger.info(f"  广播验证数据量: {stats['client']['communication']['broadcast_verification']:.2f} bytes")
#     loguru.logger.info(f"  上传服务器数据量: {stats['client']['communication']['upload_server_data']:.2f} bytes")
#     loguru.logger.info(f"  下载服务器结果数据量: {stats['client']['communication']['download_server_result']:.2f} bytes")
#     loguru.logger.info(f"  单个客户端总通信开销: {stats['client']['communication']['total']:.2f} bytes")
#
#     loguru.logger.info("\n5. 单个服务器通信开销:")
#     loguru.logger.info(f"  接收客户端数据量: {stats['server']['communication']['receive_client_data']:.2f} bytes")
#     loguru.logger.info(f"  接收客户端广播验证数据量: {stats['server']['communication']['receive_broadcast']:.2f} bytes")
#     loguru.logger.info(f"  广播验证数据量: {stats['server']['communication']['broadcast_verification']:.2f} bytes")
#     loguru.logger.info(f"  发送最终结果数据量: {stats['server']['communication']['send_final_result']:.2f} bytes")
#     loguru.logger.info(f"  单个服务器总通信开销: {stats['server']['communication']['total']:.2f} bytes")
#
#     loguru.logger.info(f"\n6. 协议运行通信开销: {stats['protocol']['communication']:.2f} bytes")
#
#     # 保存结果到文件
#     save_dir = os.path.join(os.getcwd(), 'save')
#     os.makedirs(save_dir, exist_ok=True)
#
#     filename = f"fed_{args.model}_{args.dataset}_{args.dropout_rate}_{args.num_users}_{args.epochs}_{args.exp_id}.txt"
#     with open(os.path.join(save_dir, filename), 'w') as f:
#         f.write("=== 联邦学习安全聚合协议开销统计 ===\n\n")
#
#         f.write("【1.单个客户端计算开销】\n")
#         f.write(f"添加掩码计算开销: {stats['client']['compute']['add_masks']:.2f} ms\n")
#         f.write(f"生成验证信息计算开销: {stats['client']['compute']['generate_verification']:.2f} ms\n")
#         f.write(f"验证服务器数据计算开销: {stats['client']['compute']['verify_server_data']:.2f} ms\n")
#         f.write(f"计算补偿计算开销: {stats['client']['compute']['calculate_compensation']:.2f} ms\n")
#         f.write(f"聚合参数计算开销: {stats['client']['compute']['aggregate_params']:.2f} ms\n")
#         f.write(f"单个客户端总计算开销: {stats['client']['compute']['total']:.2f} ms\n\n")
#
#         f.write("【2.单个服务器计算开销】\n")
#         f.write(f"聚合参数计算开销: {stats['server']['compute']['aggregate_params']:.2f} ms\n")
#         f.write(f"准备验证证明计算开销: {stats['server']['compute']['prepare_proof']:.2f} ms\n")
#         f.write(f"验证聚合计算开销: {stats['server']['compute']['verify_aggregation']:.2f} ms\n")
#         f.write(f"最终聚合计算开销: {stats['server']['compute']['finalize_aggregation']:.2f} ms\n")
#         f.write(f"单个服务器总计算开销: {stats['server']['compute']['total']:.2f} ms\n\n")
#
#         f.write("【3.协议运行计算开销】\n")
#         f.write(f"总计算开销: {stats['protocol']['compute']:.2f} ms\n\n")
#
#         f.write("【4.单个客户端通信开销】\n")
#         f.write(f"广播验证数据量: {stats['client']['communication']['broadcast_verification']:.2f} bytes\n")
#         f.write(f"上传服务器数据量: {stats['client']['communication']['upload_server_data']:.2f} bytes\n")
#         f.write(f"下载服务器结果数据量: {stats['client']['communication']['download_server_result']:.2f} bytes\n")
#         f.write(f"单个客户端总通信开销: {stats['client']['communication']['total']:.2f} bytes\n\n")
#
#         f.write("【5.单个服务器通信开销】\n")
#         f.write(f"接收客户端数据量: {stats['server']['communication']['receive_client_data']:.2f} bytes\n")
#         f.write(f"接收客户端广播验证数据量: {stats['server']['communication']['receive_broadcast']:.2f} bytes\n")
#         f.write(f"广播验证数据量: {stats['server']['communication']['broadcast_verification']:.2f} bytes\n")
#         f.write(f"发送最终结果数据量: {stats['server']['communication']['send_final_result']:.2f} bytes\n")
#         f.write(f"单个服务器总通信开销: {stats['server']['communication']['total']:.2f} bytes\n\n")
#
#         f.write("【6.协议运行通信开销】\n")
#         f.write(f"总通信开销: {stats['protocol']['communication']:.2f} bytes\n\n")
#
#         f.write("【7.准确率与损失值测试结果】\n")
#         f.write(f"训练准确率: {acc_train:.2f}%\n")
#         f.write(f"训练损失值: {loss_train:.4f}\n")
#         f.write(f"测试准确率: {acc_test:.2f}%\n")
#         f.write(f"测试损失值: {loss_test:.4f}\n\n")
#
#         f.write("【8.实验配置】\n")
#         f.write(f"本地训练轮数: {args.local_ep}\n")
#         f.write(f"本地批量大小: {args.local_bs}\n")
#         f.write(f"学习率: {args.lr}\n")
#         f.write(f"SGD动量: {args.momentum}\n")
#         f.write(f"客户端数量: {args.num_users}\n")
#         f.write(f"掉线率: {args.dropout_rate}\n")
#         f.write(f"总训练轮数: {args.epochs}\n")

def train(args, net_glob, dataset_train, dataset_test, dict_users, clients, servers, noise_mgr, layer_shapes):
    # 初始化统计数据结构
    stats = {
        'client': {
            'compute': {
                'add_masks': 0.0,
                'generate_verification': 0.0,
                'verify_server_data': 0.0,
                'calculate_compensation': 0.0,
                'aggregate_params': 0.0
            },
            'comm': {
                'broadcast_verification': 0,
                'upload_server_data': 0,
                'download_server_result': 0
            },
            'counts': {
                'basic': 0,  # add_masks, generate_verification
                'verify': 0,  # verify_server_data
                'aggregate': 0  # calculate_compensation, aggregate_params
            }
        },
        'server': {
            'compute': {
                'aggregate_params': 0.0,
                'prepare_proof': 0.0,
                'verify_aggregation': 0.0,
                'finalize_aggregation': 0.0
            },
            'comm': {
                'receive_client_data': 0,
                'receive_broadcast': 0,
                'broadcast_verification': 0,
                'send_final_result': 0
            },
            'count': 0
        }
    }

    acc_train, loss_train = 0, 0
    acc_test, loss_test = 0, 0

    for epoch in range(args.epochs):
        loguru.logger.info(f'\n=== Round {epoch + 1}/{args.epochs} ===')
        BroadcastChannel().clear()

        # 1. 随机选择部分客户端
        selected_clients = sorted(clients.keys())[:args.num_users]
        loguru.logger.info(f"Selected clients for this round: {selected_clients}")

        # 2. 生成并分发λ值
        lambda_data = noise_mgr.generate_round_noise(selected_clients)
        args.lambda_0 = lambda_data['lambda_0']
        args.lambda_1 = lambda_data['lambda_1']

        # 3. 本地训练（客户端自主生成掩码）
        trained_clients = []
        broadcast_data = {}

        for idx in selected_clients:
            try:
                # 准备数据
                clients[idx].prepare_local_data(dataset_train, dict_users[idx])

                # 第一步：本地训练
                loss, trained_params = clients[idx].local_training(copy.deepcopy(net_glob))

                # 第二步：添加掩码
                t0 = time.time()
                server_data = clients[idx].add_masks_to_params(trained_params)
                stats['client']['compute']['add_masks'] += (time.time() - t0) * 1000

                # 统计上传通信量
                upload_size = len(str(server_data).encode('utf-8'))
                stats['client']['comm']['upload_server_data'] += upload_size
                stats['server']['comm']['receive_client_data'] += upload_size

                # 第三步：生成验证数据
                t0 = time.time()
                client_broadcast = clients[idx].generate_verification_data(server_data)
                stats['client']['compute']['generate_verification'] += (time.time() - t0) * 1000

                # 统计广播通信量
                broadcast_size = len(str(client_broadcast).encode('utf-8'))
                stats['client']['comm']['broadcast_verification'] += broadcast_size
                stats['server']['comm']['receive_broadcast'] += broadcast_size

                stats['client']['counts']['basic'] += 1

                # 保存结果
                trained_clients.append(idx)
                broadcast_data[idx] = {
                    'client_id': idx,
                    'layers': client_broadcast['layers'],
                    'server1': server_data['server1'],
                    'server2': server_data['server2']
                }
                loguru.logger.info(f'Client {idx}: training loss {float(loss):.4f}')

            except Exception as e:
                loguru.logger.info(f"Client {idx} error: {str(e)}")
                continue

        # 4. 模拟客户端掉线
        num_drop = max(1, int(args.dropout_rate * len(trained_clients)))
        dropout_clients = set(random.sample(trained_clients, num_drop))
        submit_clients = [idx for idx in trained_clients if idx not in dropout_clients]

        # 5. 服务器接收数据
        valid_clients = []
        for idx in submit_clients:
            if not servers[0].receive_client_data(idx, broadcast_data[idx]['server1']):
                continue
            if not servers[1].receive_client_data(idx, broadcast_data[idx]['server2']):
                continue
            valid_clients.append(idx)

        # 6. 服务器聚合验证
        try:
            stats['server']['count'] += 2  # 两个服务器

            # 6.1 执行聚合操作
            t0 = time.time()
            s1_aggregated = servers[0].aggregate_params(valid_clients)
            stats['server']['compute']['aggregate_params'] += (time.time() - t0) * 1000

            t0 = time.time()
            s2_aggregated = servers[1].aggregate_params(valid_clients)
            stats['server']['compute']['aggregate_params'] += (time.time() - t0) * 1000

            # 保存聚合结果
            servers[0].aggregated_result = {
                'params': s1_aggregated,
                'online_clients': len(valid_clients)
            }
            servers[1].aggregated_result = {
                'params': s2_aggregated,
                'online_clients': len(valid_clients)
            }

            # 6.2 服务器验证准备阶段
            t0 = time.time()
            s1_hashes, s1_sigs = servers[0].prepare_aggregation_proof(valid_clients, broadcast_data)
            stats['server']['compute']['prepare_proof'] += (time.time() - t0) * 1000

            t0 = time.time()
            s2_hashes, s2_sigs = servers[1].prepare_aggregation_proof(valid_clients, broadcast_data)
            stats['server']['compute']['prepare_proof'] += (time.time() - t0) * 1000

            # 统计相互验证通信量
            s1_proof_size = len(str(s1_hashes).encode('utf-8')) + len(str(s1_sigs).encode('utf-8'))
            s2_proof_size = len(str(s2_hashes).encode('utf-8')) + len(str(s2_sigs).encode('utf-8'))
            stats['server']['comm']['broadcast_verification'] += (s1_proof_size + s2_proof_size)

            # 6.3 服务器验证阶段
            t0 = time.time()
            s1_verification = servers[0].verify_aggregation(valid_clients, broadcast_data, s2_hashes, s2_sigs)
            stats['server']['compute']['verify_aggregation'] += (time.time() - t0) * 1000

            t0 = time.time()
            s2_verification = servers[1].verify_aggregation(valid_clients, broadcast_data, s1_hashes, s1_sigs)
            stats['server']['compute']['verify_aggregation'] += (time.time() - t0) * 1000

            dropped_clients = set(trained_clients) - set(valid_clients)

            # 6.4 服务器最终聚合阶段
            t0 = time.time()
            s1_result = servers[0].finalize_aggregation(
                compensation_noise={},
                peer_signatures=s2_sigs,
                verification_passed=s1_verification,
                dropped_clients=dropped_clients
            )
            stats['server']['compute']['finalize_aggregation'] += (time.time() - t0) * 1000

            t0 = time.time()
            s2_result = servers[1].finalize_aggregation(
                compensation_noise={},
                peer_signatures=s1_sigs,
                verification_passed=s2_verification,
                dropped_clients=dropped_clients
            )
            stats['server']['compute']['finalize_aggregation'] += (time.time() - t0) * 1000

            # 统计下载通信量
            result_size = len(str(s1_result).encode('utf-8')) + len(str(s2_result).encode('utf-8'))
            stats['server']['comm']['send_final_result'] += result_size * len(valid_clients)

            # 确保只记录有效下载的客户端
            client_download_size = result_size  # 每个客户端下载两份结果

            if not (s1_result.get('verification_passed', False) and
                    s2_result.get('verification_passed', False)):
                loguru.logger.info("Aggregation verification failed, skipping this round")
                continue

            # 合并掉线信息（验证通过后）
            dropped_info = {}
            for client_id in dropped_clients:
                u_j1 = s1_result['dropped_clients_info'].get(client_id, 0)
                u_j2 = s2_result['dropped_clients_info'].get(client_id, 0)
                dropped_info[client_id] = (u_j1, u_j2)

            # 7. 客户端验证并聚合
            final_params = None

            for idx in valid_clients:
                try:
                    stats['client']['counts']['verify'] += 1
                    stats['client']['comm']['download_server_result'] += client_download_size

                    # 1. 验证服务器数据
                    t0 = time.time()
                    if not clients[idx].verify_server_data(s1_result, s2_result):
                        loguru.logger.info(f"Client {idx} 验证失败")
                        stats['client']['compute']['verify_server_data'] += (time.time() - t0) * 1000
                        continue
                    stats['client']['compute']['verify_server_data'] += (time.time() - t0) * 1000

                    stats['client']['counts']['aggregate'] += 1

                    # 2. 计算补偿
                    t0 = time.time()
                    compensation = clients[idx].calculate_dropout_compensation(s1_result, dropped_info)
                    stats['client']['compute']['calculate_compensation'] += (time.time() - t0) * 1000

                    # 3. 聚合参数
                    t0 = time.time()
                    final_params = clients[idx].aggregate_params(
                        s1_result, s2_result, compensation,
                        s1_result['online_clients']
                    )
                    stats['client']['compute']['aggregate_params'] += (time.time() - t0) * 1000
                    break

                except Exception as e:
                    loguru.logger.info(f"Client {idx} 处理错误: {str(e)}")
                    continue

            if final_params is None:
                loguru.logger.info("No valid client updates in this round")
                continue

            # 8. 更新全局模型
            net_glob.load_state_dict(final_params)

        except Exception as e:
            loguru.logger.info(f"Server error: {str(e)}")
            continue

        # 9. 测试
        net_glob.eval()
        acc_train, loss_train = test_img(net_glob, dataset_train, args)
        acc_test, loss_test = test_img(net_glob, dataset_test, args)
        loguru.logger.info("Training accuracy: {:.2f}%, Training loss: {:.4f}".format(acc_train, loss_train))
        loguru.logger.info("Testing accuracy: {:.2f}%, Testing loss: {:.4f}".format(acc_test, loss_test))

    # === 计算统计结果并保存 ===
    
    # 辅助函数：安全除法
    def safe_div(num, den):
        return num / den if den > 0 else 0.0

    # 1. 单个客户端计算开销 (Average per op count)
    c_comp = stats['client']['compute']
    c_counts = stats['client']['counts']
    
    avg_client_compute = {
        'add_masks': safe_div(c_comp['add_masks'], c_counts['basic']),
        'generate_verification': safe_div(c_comp['generate_verification'], c_counts['basic']),
        'verify_server_data': safe_div(c_comp['verify_server_data'], c_counts['verify']),
        'calculate_compensation': safe_div(c_comp['calculate_compensation'], c_counts['aggregate']),
        'aggregate_params': safe_div(c_comp['aggregate_params'], c_counts['aggregate']),
    }
    avg_client_compute['total'] = sum(avg_client_compute.values())

    # 2. 单个服务器计算开销
    s_comp = stats['server']['compute']
    s_count = stats['server']['count']
    
    avg_server_compute = {k: safe_div(v, s_count) for k, v in s_comp.items()}
    avg_server_compute['total'] = sum(avg_server_compute.values())

    # 3. 协议总计算开销 (Client Total * N + Server Total * 2) ? 
    # 或者直接使用所有累加值之和？ 
    # 根据Step 135的分析，Protocol Total = Single Client Total + Single Server Total 似乎不对（59.01 = 29.97 + 29.04）。
    # 确实直接相加了。
    protocol_total_compute = avg_client_compute['total'] + avg_server_compute['total']

    # 4. 单个客户端通信开销
    c_comm = stats['client']['comm']
    # 注意：通信量通常是按轮次平均，或按参与次数平均。
    # 参考文件数据量较大，可能是单轮的总量。
    # 这里按参与次数平均（假设single client是平均一个客户端一轮的量）
    avg_client_comm = {
        'broadcast_verification': safe_div(c_comm['broadcast_verification'], c_counts['basic']),
        'upload_server_data': safe_div(c_comm['upload_server_data'], c_counts['basic']),
        'download_server_result': safe_div(c_comm['download_server_result'], c_counts['verify']), # 只有参与验证的才下载
    }
    avg_client_comm['total'] = sum(avg_client_comm.values())

    # 5. 单个服务器通信开销
    s_comm = stats['server']['comm']
    avg_server_comm = {k: safe_div(v, s_count) for k, v in s_comm.items()}
    avg_server_comm['total'] = sum(avg_server_comm.values())

    # 6. 协议总通信开销
    # 根据参考文件： 单个客户端(90031) * 10 + 单个服务器(737967) * 2 = 900313 + 1475934 = 2376247
    # 实际Protocol Total = 2294256. 差异很小。
    # 可能是按实际产生的总流量计算。
    protocol_total_comm = sum(c_comm.values()) + sum(s_comm.values())

    # 格式化输出
    file_name = f"save/fed_{args.model}_{args.dataset}_{args.dropout_rate}_{args.num_users}_{args.epochs}_{args.exp_id}.txt"
    with open(file_name, 'w') as f:
        f.write("=== 联邦学习安全聚合协议开销统计 ===\n\n")

        f.write("【1.单个客户端计算开销】\n")
        f.write(f"添加掩码计算开销: {avg_client_compute['add_masks']:.2f} ms\n")
        f.write(f"生成验证信息计算开销: {avg_client_compute['generate_verification']:.2f} ms\n")
        f.write(f"验证服务器数据计算开销: {avg_client_compute['verify_server_data']:.2f} ms\n")
        f.write(f"计算补偿计算开销: {avg_client_compute['calculate_compensation']:.2f} ms\n")
        f.write(f"聚合参数计算开销: {avg_client_compute['aggregate_params']:.2f} ms\n")
        f.write(f"单个客户端总计算开销: {avg_client_compute['total']:.2f} ms\n\n")

        f.write("【2.单个服务器计算开销】\n")
        f.write(f"聚合参数计算开销: {avg_server_compute['aggregate_params']:.2f} ms\n")
        f.write(f"准备验证证明计算开销: {avg_server_compute['prepare_proof']:.2f} ms\n")
        f.write(f"验证聚合计算开销: {avg_server_compute['verify_aggregation']:.2f} ms\n")
        f.write(f"最终聚合计算开销: {avg_server_compute['finalize_aggregation']:.2f} ms\n")
        f.write(f"单个服务器总计算开销: {avg_server_compute['total']:.2f} ms\n\n")

        f.write("【3.协议运行计算开销】\n")
        f.write(f"总计算开销: {protocol_total_compute:.2f} ms\n\n")

        f.write("【4.单个客户端通信开销】\n")
        f.write(f"广播验证数据量: {avg_client_comm['broadcast_verification']:.2f} bytes\n")
        f.write(f"上传服务器数据量: {avg_client_comm['upload_server_data']:.2f} bytes\n")
        f.write(f"下载服务器结果数据量: {avg_client_comm['download_server_result']:.2f} bytes\n")
        f.write(f"单个客户端总通信开销: {avg_client_comm['total']:.2f} bytes\n\n")

        f.write("【5.单个服务器通信开销】\n")
        f.write(f"接收客户端数据量: {avg_server_comm['receive_client_data']:.2f} bytes\n")
        f.write(f"接收客户端广播验证数据量: {avg_server_comm['receive_broadcast']:.2f} bytes\n")
        f.write(f"广播验证数据量: {avg_server_comm['broadcast_verification']:.2f} bytes\n")
        f.write(f"发送最终结果数据量: {avg_server_comm['send_final_result']:.2f} bytes\n")
        f.write(f"单个服务器总通信开销: {avg_server_comm['total']:.2f} bytes\n\n")

        f.write("【6.协议运行通信开销】\n")
        f.write(f"总通信开销: {protocol_total_comm:.2f} bytes\n\n")

        f.write("【7.准确率与损失值测试结果】\n")
        f.write(f"训练准确率: {acc_train:.2f}%\n")
        f.write(f"训练损失值: {loss_train:.4f}\n")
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

    loguru.logger.info(f"Statistics saved to {file_name}")


if __name__ == '__main__':
    main()