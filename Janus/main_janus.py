"""
Janus协议的主程序文件 (重构适配版)
"""

# 导入copy模块，用于深度复制对象
import copy
# 导入numpy模块，用于数值计算
import numpy as np
# 导入pickle模块，用于序列化数据以计算传输大小
import pickle
# 导入sys模块，用于获取对象大小
import sys
# 导入torch模块，用于构建和训练神经网络
import torch
# 导入datetime模块，用于记录日志时间
import datetime
# 导入time模块，用于测量执行时间
import time
# 导入colorama模块，用于彩色输出
try:
    from colorama import init, Fore, Style
    init(autoreset=True)  # 自动重置颜色
    COLORAMA_AVAILABLE = True
except ImportError:
    COLORAMA_AVAILABLE = False
    Fore = type('Fore', (), {'GREEN': '', 'RED': ''})  # 空类
    Style = type('Style', (), {'RESET_ALL': ''})  # 空类
# 从utils包导入options模块，用于解析命令行参数
from utils.options import args_parser
# 从utils包导入sampling模块，用于数据采样
from utils.sampling import mnist_iid, mnist_noniid, cifar_iid
# 从utils包导入janus_core模块，使用其中的密码学原语
from utils.janus_core import JanusCore
# 从models包导入Nets模块，包含各种神经网络模型
from models.Nets import CNNCifar, CNNMnist, MLP
# 从models包导入JanusClient模块，包含客户端实现
from models.JanusClient import JanusClient
# 从models包导入JanusServer模块，包含服务器实现
from models.JanusServer import MainServer, AssistantServer
# 从utils包导入性能统计模块
from utils.performance_tracker import PerformanceTracker
# 从models包导入test模块，用于测试模型性能
from models.test import test_img
# 从torchvision包导入datasets和transforms模块，用于数据处理
from torchvision import datasets, transforms

# 程序入口点，只有直接运行此脚本时才会执行
if __name__ == '__main__':
    # 1. 参数与设备配置
    # 解析命令行参数
    args = args_parser()
    # 配置设备，优先使用CUDA GPU，否则使用CPU
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() and args.gpu != -1 else 'cpu')
    # 根据参数初始化JanusCore素数位数
    JanusCore.initialize_with_prime_bits(args.prime_bits)
    # 打印系统启动日志
    print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [系统] Janus协议复现 - 严格模式 | 性能测试友好版")
    print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [系统] 使用 {args.prime_bits} 位素数进行模幂运算")
    print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [系统] 承诺计算比例: {args.commitment_ratio}")

    # 2. 数据加载
    # 根据数据集类型加载相应的数据
    if args.dataset == 'mnist':
        # 定义MNIST数据的变换操作：转换为张量并标准化
        trans_mnist = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        # 加载MNIST训练数据集
        dataset_train = datasets.MNIST('./data/mnist/', train=True, download=True, transform=trans_mnist)
        # 加载MNIST测试数据集
        dataset_test = datasets.MNIST('./data/mnist/', train=False, download=True, transform=trans_mnist)

        # 根据是否IID分布选择相应的数据划分方法
        if args.iid:
            # 使用IID方式划分数据
            dict_users = mnist_iid(dataset_train, args.num_users)
        else:
            # 使用非IID方式划分数据
            dict_users = mnist_noniid(dataset_train, args.num_users)
    elif args.dataset == 'cifar':
        # 定义CIFAR数据的变换操作：转换为张量并标准化
        trans_cifar = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        # 加载CIFAR训练数据集
        dataset_train = datasets.CIFAR10('./data/cifar', train=True, download=True, transform=trans_cifar)
        # 加载CIFAR测试数据集
        dataset_test = datasets.CIFAR10('./data/cifar', train=False, download=True, transform=trans_cifar)
        
        # 根据是否IID分布选择相应的数据划分方法
        if args.iid:
            # 使用IID方式划分数据
            dict_users = cifar_iid(dataset_train, args.num_users)
        else:
            # 非IID方式不支持，退出程序
            exit('错误: 仅支持 CIFAR-10 IID')
    else:
        # 不支持的数据集类型，退出程序
        exit('错误: 仅支持 MNIST 和 CIFAR-10 数据集')

    # 3. 模型初始化
    # 根据模型类型和数据集类型初始化相应的神经网络模型
    if args.model == 'cnn' and args.dataset == 'mnist':
        # 初始化MNIST CNN模型
        net_glob = CNNMnist(args=args).to(args.device)
    elif args.model == 'cnn' and args.dataset == 'cifar':
        # 初始化CIFAR CNN模型
        net_glob = CNNCifar(args=args).to(args.device)
    elif args.model == 'mlp':
        # 初始化MLP模型
        if args.dataset == 'mnist':
            # MNIST数据集的MLP模型
            net_glob = MLP(dim_in=28*28, dim_hidden=200, dim_out=args.num_classes).to(args.device)
        elif args.dataset == 'cifar':
            # CIFAR数据集的MLP模型
            net_glob = MLP(dim_in=3*32*32, dim_hidden=200, dim_out=args.num_classes).to(args.device)
    else:
        # 不支持的模型或数据集组合，退出程序
        exit('错误: 不支持的模型或数据集组合')
        
    # 设置模型为训练模式
    net_glob.train()

    # 4. 密钥与服务器初始化
    # 打印密钥生成日志
    print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [系统] 设置阶段: S1 密钥生成...")
    # 生成助手服务器S1的密钥对
    s1_sk, s1_pk = JanusCore.keygen()

    # 初始化主服务器S0
    S0 = MainServer(args)
    # 初始化助手服务器S1，并传入私钥
    S1 = AssistantServer(sk=s1_sk)

    # 初始化客户端列表
    clients = []
    # 根据用户数量创建相应数量的客户端
    for idx in range(args.num_users):
        # 创建Janus客户端实例并添加到列表中
        clients.append(JanusClient(args, dataset_train, dict_users[idx], s1_pk, client_index=idx))

    # 打印系统初始化完成日志
    print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [系统] 系统初始化完成，开始 {args.epochs} 轮训练")

    # 5. 训练循环
    # 进行多轮训练
    total_selected_clients = 0  # 跟踪实际参与训练的客户端总数
    
    for iter in range(args.epochs):
        # 打印当前训练轮次日志
        print(f'\n[{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [系统] === 第 {iter+1} 轮训练 ===')

        # 5.1 客户端选择与掉线模拟
        # 计算需要参与训练的客户端数量
        m = max(int(args.frac * args.num_users), 1)
        # 随机选择参与训练的客户端索引
        idxs_users = np.random.choice(range(args.num_users), m, replace=False)

        # 重置客户端状态
        for idx in idxs_users:
            # 重置客户端的掉线选择状态
            clients[idx].selected_for_dropout = False
            # 重置客户端的实际掉线状态
            clients[idx].dropped_out = False

        # 计算掉线客户端数量（用于后续训练后的掉线判断）
        drop_count = 0
        if args.dropout_rate > 0:
            drop_count = min(round(len(idxs_users) * args.dropout_rate), len(idxs_users))
            # 打印掉线模拟日志
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [系统] 预计掉线客户端数: {drop_count}")

        # 准备数据容器
        data_s0_updates = []     # 发给S0的掩码更新
        data_s0_commitments = [] # 发给S0的承诺 (致盲部分)
        data_s1_secrets = []     # 发给S1的加密秘密 (掩码种子)
        data_s1_commitments = [] # 发给S1的承诺 (完整部分)

        active_client_indices = [] # 记录活跃客户端索引

        # 5.2 本地训练
        # 计算总客户端数量
        total_clients = len(idxs_users)
        # 打印本地训练开始日志
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段1] 本地训练 (共 {total_clients} 个客户端)...")
        # 记录训练开始时间
        t_start_train = time.time()
        # 随机选择掉线的客户端索引（训练后掉线）
        dropped_indices = set()
        if args.dropout_rate > 0 and drop_count > 0:
            dropped_indices = set(np.random.choice(idxs_users, drop_count, replace=False))

        # 遍历选中的客户端进行本地训练
        for client_idx, idx in enumerate(idxs_users, 1):
            # 获取当前客户端
            client = clients[idx]
            # 深度复制全局模型作为本地模型
            net_local = copy.deepcopy(net_glob)
            # 在客户端上进行本地训练并生成承诺
            _, payload = client.train_and_commit(net_local, client_idx, total_clients)

            # 在上传数据前决定是否掉线（训练已完成）
            client.dropped_out = idx in dropped_indices
            if client.dropped_out:
                print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{client.client_id}] 客户端在训练后掉线，不上传梯度")

            # 每个被选中的客户端都参与了训练（即使掉线），所以增加计数
            total_selected_clients += 1

            # 如果客户端没有掉线，则收集其数据
            if not client.dropped_out:
                # 模拟网络分包，收集掩码更新数据 (发给S0)
                data_s0_updates.append(payload['masked_update'])
                # 收集承诺致盲部分数据 (发给S0)
                data_s0_commitments.append(payload['commitment_r'])

                # 收集加密秘密数据 (发给S1)
                data_s1_secrets.append(payload['encrypted_secrets'])
                # 收集完整承诺数据 (发给S1)
                data_s1_commitments.append(payload['commitment_full'])

                # 记录活跃客户端索引
                active_client_indices.append(idx)
        # 打印本地训练完成日志
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段1] 耗时: {time.time() - t_start_train:.2f}s | 有效客户端: {len(active_client_indices)}")

        # 如果没有活跃客户端，则跳过本轮训练
        if len(active_client_indices) == 0:
            continue

        # 5.3 服务器处理 (S0 & S1 独立并行)
        # 获取向量长度
        vec_len = len(data_s0_updates[0])

        # --- S0 任务 ---
        # 打印S0聚合开始日志
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段2] S0 聚合...")
        # 调用重构后的S0方法进行掩码更新聚合
        s0_agg_update_vec = S0.aggregate_masked_updates(data_s0_updates)
        # 调用S0方法进行承诺致盲部分(Cr)聚合
        s0_agg_commitment = S0.aggregate_commitments(data_s0_commitments)
        # S0聚合完成，各操作耗时已在方法内部输出

        # 记录S0通信开销
        import sys
        from utils.comm_stats import GlobalCommunicationManager
        comm_manager = GlobalCommunicationManager()
        # 计算接收的梯度总和数据量
        received_masked_gradients_total_size = sum(sys.getsizeof(pickle.dumps(update)) for update in data_s0_updates)
        # 计算接收的致盲承诺总和数据量
        received_blind_commitments_total_size = sum(sys.getsizeof(pickle.dumps(commitment)) for commitment in data_s0_commitments)

        # 记录单轮数据
        comm_manager.comm_stats.record_s0_communication('received_masked_gradients_total_size', received_masked_gradients_total_size)
        comm_manager.comm_stats.record_s0_communication('received_blind_commitments_total_size', received_blind_commitments_total_size)

        # 累加到多轮统计
        comm_manager.comm_stats.record_s0_communication_cumulative('received_masked_gradients_total_size', received_masked_gradients_total_size)
        comm_manager.comm_stats.record_s0_communication_cumulative('received_blind_commitments_total_size', received_blind_commitments_total_size)

        # 记录发送给客户端的数据量
        sent_aggregated_masked_gradients_size = sys.getsizeof(pickle.dumps(s0_agg_update_vec))
        sent_aggregated_blind_commitments_size = sys.getsizeof(pickle.dumps(s0_agg_commitment))

        # 记录单轮数据
        comm_manager.comm_stats.record_s0_communication('sent_aggregated_masked_gradients_size', sent_aggregated_masked_gradients_size)
        comm_manager.comm_stats.record_s0_communication('sent_aggregated_blind_commitments_size', sent_aggregated_blind_commitments_size)

        # 累加到多轮统计
        comm_manager.comm_stats.record_s0_communication_cumulative('sent_aggregated_masked_gradients_size', sent_aggregated_masked_gradients_size)
        comm_manager.comm_stats.record_s0_communication_cumulative('sent_aggregated_blind_commitments_size', sent_aggregated_blind_commitments_size)

        # --- S1 任务 ---
        # 打印S1处理开始日志
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段3] S1 解密与聚合...")
        # 调用重构后的S1方法进行秘密解密 (仅解密种子)
        S1.decrypt_secrets(data_s1_secrets)          # 步骤A: 解密
        # 调用重构后的S1方法进行掩码聚合
        s1_agg_mask_vec = S1.aggregate_masks(vec_len) # 步骤B: 聚合掩码
        # 调用S1方法进行完整承诺(C)聚合 (原协议中S1不聚合r，而是聚合完整承诺)
        s1_agg_commitment = S1.aggregate_commitments(data_s1_commitments) # 步骤C: 聚合完整承诺
        # S1聚合完成，各操作耗时已在方法内部输出

        # 记录S1通信开销
        # 计算S1接收的加密掩码种子总和数据量
        import pickle
        import sys
        received_encrypted_masks_total_size = sum(sys.getsizeof(pickle.dumps(secret['enc_seed'])) for secret in data_s1_secrets)
        # 计算S1接收的完整承诺总和数据量
        received_full_commitments_total_size = sum(sys.getsizeof(pickle.dumps(commitment)) for commitment in data_s1_commitments)

        # 记录S1接收数据的单轮数据
        comm_manager.comm_stats.record_s1_communication('received_encrypted_masks_total_size', received_encrypted_masks_total_size)
        comm_manager.comm_stats.record_s1_communication('received_full_commitments_total_size', received_full_commitments_total_size)

        # 累加到多轮统计
        comm_manager.comm_stats.record_s1_communication_cumulative('received_encrypted_masks_total_size', received_encrypted_masks_total_size)
        comm_manager.comm_stats.record_s1_communication_cumulative('received_full_commitments_total_size', received_full_commitments_total_size)

        # 记录S1发送给客户端的数据量（聚合后的掩码和完整承诺）
        sent_aggregated_masks_size = sys.getsizeof(pickle.dumps(s1_agg_mask_vec))
        sent_aggregated_full_commitments_size = sys.getsizeof(pickle.dumps(s1_agg_commitment))

        # 记录S1发送数据的单轮数据
        comm_manager.comm_stats.record_s1_communication('sent_aggregated_masks_size', sent_aggregated_masks_size)
        comm_manager.comm_stats.record_s1_communication('sent_aggregated_full_commitments_size', sent_aggregated_full_commitments_size)

        # 累加到多轮统计
        comm_manager.comm_stats.record_s1_communication_cumulative('sent_aggregated_masks_size', sent_aggregated_masks_size)
        comm_manager.comm_stats.record_s1_communication_cumulative('sent_aggregated_full_commitments_size', sent_aggregated_full_commitments_size)

        # 5.4 客户端验证 (去掩码)
        # 打印客户端验证开始日志
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段4] 客户端验证 (Client-side)...")

        # 记录解掩码开始时间
        start_unmask = time.time()
        # 客户端执行去掩码: Sum(X) = Sum(Y) - Sum(Mask)
        # 这里使用了 janus_core 的向量减法
        final_sum_weights_int = JanusCore.subtract_vectors(s0_agg_update_vec, s1_agg_mask_vec)
        # 记录解掩码结束时间
        end_unmask = time.time()
        # 计算解掩码耗时
        unmask_time = end_unmask - start_unmask
        
        # 输出解掩码耗时日志
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段4] 客户端解掩码耗时: {unmask_time*1000:.4f}毫秒")
        
        # 为所有活跃客户端累加解掩码时间
        for idx in active_client_indices:
            clients[idx].add_unmask_time(unmask_time)

        # 根据full_verification参数决定验证方式
        # 在进行验证前，对聚合向量进行检查，确保数值稳定性
        # 检查是否有异常大的数值
        if final_sum_weights_int and len(final_sum_weights_int) > 0:
            max_val = max(abs(x) for x in final_sum_weights_int)
            if max_val > 1e15:  # 如果有异常大的值，可能表示数值不稳定
                print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [警告] 检测到异常大的聚合值: {max_val}，可能影响验证稳定性")
        
        if args.full_verification:
            # 全验证模式：所有活跃客户端都进行验证
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段4] 启用完整验证模式，所有 {len(active_client_indices)} 个活跃客户端都将进行验证")
            is_secure = True  # 初始设为True
            verification_start_time = time.time()
            for verification_idx, idx in enumerate(active_client_indices, 1):
                verifier = clients[idx]
                # 验证完整性 (SHC 模式)
                # 传入 S0 聚合的 Cr 和 S1 聚合的 C
                current_verification_result = verifier.verify_final_model(final_sum_weights_int, s0_agg_update_vec, s1_agg_mask_vec, s0_agg_commitment, s1_agg_commitment, verification_idx, len(active_client_indices))
                if not current_verification_result:
                    is_secure = False  # 有任何一个客户端验证失败，则整体失败
                    break
            verification_time = time.time() - verification_start_time
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段4] 完整验证完成，耗时: {verification_time:.4f}s")
        else:
            # 简化验证模式：只有一个活跃客户端进行验证
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段4] 启用简化验证模式，仅由客户端 {active_client_indices[0]} 进行验证")
            verifier = clients[active_client_indices[0]]
            # 验证完整性 (SHC 模式)
            # 传入 S0 聚合的 Cr 和 S1 聚合的 C
            is_secure = verifier.verify_final_model(final_sum_weights_int, s0_agg_update_vec, s1_agg_mask_vec, s0_agg_commitment, s1_agg_commitment, 1, 1)

        # 如果验证通过
        if is_secure:
            # 打印验证通过日志
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段4] 验证通过.")

            # 5.5 模型更新
            # 打印全局模型更新日志
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段5] 全局模型更新...")
            # S0 根据验证通过的结果更新模型
            # 注意：传入 len(active_client_indices) 用于计算平均值
            net_glob = S0.update_global_model(final_sum_weights_int, net_glob, len(active_client_indices))

            # 测试
            # 设置模型为评估模式
            net_glob.eval()
            # 测试模型性能
            acc_test, loss_test = test_img(net_glob, dataset_test, args)
            # 打印测试结果日志（绿色）
            color_prefix = Fore.GREEN if COLORAMA_AVAILABLE else ''
            print(f"{color_prefix}[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段5] 结果: Accuracy {acc_test:.2f}%")
            # 设置模型为训练模式
            net_glob.train()
            
            # 增加服务器的轮次计数
            S0.increment_round()
            S1.increment_round()
            
            # 增加通信统计的轮次计数
            comm_manager = GlobalCommunicationManager()
            comm_manager.comm_stats.increment_round_count()
        else:
            # 如果验证失败，打印失败日志并跳过当前轮次，继续下一轮训练（红色）
            color_prefix = Fore.RED if COLORAMA_AVAILABLE else ''
            print(f"{color_prefix}[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [阶段4] 验证失败! 跳过本轮训练，继续下一轮.")
            continue

    # 打印训练结束日志
    print(f"\n[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [系统] 训练结束.")
    
    # 创建性能管理器并收集数据
    from utils.performance_tracker import PerformanceTracker
    from utils.comm_stats import GlobalCommunicationManager
    perf_manager = PerformanceTracker()
    
    # 更新训练统计信息
    perf_manager.update_training_stats(args.epochs, total_selected_clients, len([c for c in clients if c.round_count > 0]))
    
    # 收集客户端和服务器性能数据
    # 从客户端收集性能数据
    for client in clients:
        if hasattr(client, 'round_count') and client.round_count > 0:
            # 累加其他性能指标
            perf_manager.client_stats['total_mask_grad_enc_time'] += getattr(client, 'total_mask_grad_enc_time', 0)
            perf_manager.client_stats['total_pk_mask_enc_time'] += getattr(client, 'total_pk_mask_enc_time', 0)
            perf_manager.client_stats['total_commitment_time'] += getattr(client, 'total_commitment_time', 0)
            perf_manager.client_stats['total_verification_time'] += getattr(client, 'total_verification_time', 0)
            perf_manager.client_stats['total_unmask_time'] += getattr(client, 'total_unmask_time', 0)
    
    # 从S0服务器收集性能数据
    perf_manager.s0_stats['total_agg_masked_updates_time'] = getattr(S0, 'total_agg_masked_updates_time', 0)
    perf_manager.s0_stats['total_agg_commitments_time'] = getattr(S0, 'total_agg_commitments_time', 0)
    
    # 从S1服务器收集性能数据
    perf_manager.s1_stats['total_decrypt_time'] = getattr(S1, 'total_decrypt_time', 0)
    perf_manager.s1_stats['total_agg_masks_time'] = getattr(S1, 'total_agg_masks_time', 0)
    perf_manager.s1_stats['total_agg_commitments_time'] = getattr(S1, 'total_agg_commitments_time', 0)
    
    # 收集通信统计数据 - 只收集客户端数据
    comm_manager = GlobalCommunicationManager()
    # 从验证客户端获取通信统计信息（验证客户端记录了接收数据量）
    if clients:
        # 尝试找到进行了验证的客户端，通常是最后参与验证的客户端
        # 首先尝试使用验证客户端（如果可用）
        verification_client = None
        
        # 寻找至少有一个验证操作的客户端（即接收数据量非零的）
        for client in clients:
            if (hasattr(client, 'aggregated_masked_gradients_size') and 
                client.aggregated_masked_gradients_size > 0):
                verification_client = client
                break
        
        # 如果没有找到验证客户端，则使用第一个客户端
        if verification_client is None:
            verification_client = clients[0]
        
        # 记录发送数据量（从验证客户端获取，如果该值不存在则从第一个客户端获取）
        if hasattr(verification_client, 'masked_gradients_size'):
            comm_manager.comm_stats.record_client_communication('masked_gradients_size', getattr(verification_client, 'masked_gradients_size', 0))
        if hasattr(verification_client, 'encrypted_masks_size'):
            comm_manager.comm_stats.record_client_communication('encrypted_masks_size', getattr(verification_client, 'encrypted_masks_size', 0))
        if hasattr(verification_client, 'blind_commitments_size'):
            comm_manager.comm_stats.record_client_communication('blind_commitments_size', getattr(verification_client, 'blind_commitments_size', 0))
        if hasattr(verification_client, 'full_commitments_size'):
            comm_manager.comm_stats.record_client_communication('full_commitments_size', getattr(verification_client, 'full_commitments_size', 0))
        
        # 记录从服务器接收的数据量（从验证客户端获取）
        if hasattr(verification_client, 'aggregated_masked_gradients_size'):
            comm_manager.comm_stats.record_server_communication('aggregated_masked_gradients_size', getattr(verification_client, 'aggregated_masked_gradients_size', 0))
        if hasattr(verification_client, 'aggregated_blind_commitments_size'):
            comm_manager.comm_stats.record_server_communication('aggregated_blind_commitments_size', getattr(verification_client, 'aggregated_blind_commitments_size', 0))
        if hasattr(verification_client, 'aggregated_masks_size'):
            comm_manager.comm_stats.record_server_communication('aggregated_masks_size', getattr(verification_client, 'aggregated_masks_size', 0))
        if hasattr(verification_client, 'aggregated_full_commitments_size'):
            comm_manager.comm_stats.record_server_communication('aggregated_full_commitments_size', getattr(verification_client, 'aggregated_full_commitments_size', 0))
    
    # 打印性能统计（包括通信开销）
    from performance_stats import print_performance_stats
    # 计算参与训练的客户端数量
    trained_clients = [client for client in clients if client.round_count > 0]
    total_trained_clients = len(trained_clients)
    
    if total_trained_clients > 0:
        # 计算客户端统计数据
        client_stats = {
            'total_mask_grad_enc_time': sum(getattr(client, 'total_mask_grad_enc_time', 0) for client in trained_clients),  # 新增统计项
            'total_pk_mask_enc_time': sum(getattr(client, 'total_pk_mask_enc_time', 0) for client in trained_clients),  # 新增统计项：对掩码进行公钥加密的时间
            'total_commitment_time': sum(getattr(client, 'total_commitment_time', 0) for client in trained_clients),
            'total_verification_time': sum(getattr(client, 'total_verification_time', 0) for client in trained_clients),
            'total_unmask_time': sum(getattr(client, 'total_unmask_time', 0) for client in trained_clients),
        }
        
        # 计算客户端平均时间
        total_rounds = args.epochs
        client_stats.update({
            'avg_mask_grad_enc_time': client_stats['total_mask_grad_enc_time'] / total_selected_clients if total_selected_clients > 0 else 0,  # 新增统计项
            'avg_pk_mask_enc_time': client_stats['total_pk_mask_enc_time'] / total_selected_clients if total_selected_clients > 0 else 0,  # 新增统计项：对掩码进行公钥加密的平均时间
            'avg_commitment_time': client_stats['total_commitment_time'] / total_selected_clients if total_selected_clients > 0 else 0,
            'avg_verification_time': client_stats['total_verification_time'] / total_selected_clients if total_selected_clients > 0 else 0,
            'avg_unmask_time': client_stats['total_unmask_time'] / total_selected_clients if total_selected_clients > 0 else 0,
        })
        
        # 计算S0服务器统计数据
        server_s0_stats = {
            'total_agg_masked_updates_time': S0.total_agg_masked_updates_time,
            'total_agg_commitments_time': S0.total_agg_commitments_time,
            'avg_agg_masked_updates_time': S0.total_agg_masked_updates_time / S0.round_count if S0.round_count > 0 else 0,
            'avg_agg_commitments_time': S0.total_agg_commitments_time / S0.round_count if S0.round_count > 0 else 0,
        }
        
        # 计算S1服务器统计数据
        server_s1_stats = {
            'total_decrypt_time': S1.total_decrypt_time,
            'total_agg_masks_time': S1.total_agg_masks_time,
            'total_agg_commitments_time': S1.total_agg_commitments_time,
            'avg_decrypt_time': S1.total_decrypt_time / S1.round_count if S1.round_count > 0 else 0,
            'avg_agg_masks_time': S1.total_agg_masks_time / S1.round_count if S1.round_count > 0 else 0,
            'avg_agg_commitments_time': S1.total_agg_commitments_time / S1.round_count if S1.round_count > 0 else 0,
        }
        
        # 在训练结束时进行最终测试
        net_glob.eval()
        # 计算训练集上的准确率和损失
        acc_train, loss_train = test_img(net_glob, dataset_train, args)
        # 计算测试集上的准确率和损失
        acc_test, loss_test = test_img(net_glob, dataset_test, args)
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [系统] 最终测试: 训练集 Accuracy {acc_train:.2f}%, Loss {loss_train:.4f}")
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [系统] 最终测试: 测试集 Accuracy {acc_test:.2f}%, Loss {loss_test:.4f}")
        net_glob.train()
        
        # 打印性能统计（包括通信开销）
        print_performance_stats(client_stats, server_s0_stats, server_s1_stats, total_rounds, total_selected_clients, args=args, acc_train=acc_train, loss_train=loss_train, acc_test=acc_test, loss_test=loss_test)
