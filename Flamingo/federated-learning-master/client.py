# client.py
# !/usr/bin/env python
# -*- coding: utf-8 -*-
"""
客户端与解密器模块
严格遵循 Flamingo 论文 Figure 13 协议流程
"""

import copy
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import sys
import numpy as np
import secrets
import json
import datetime
import os
import time

from crypto_utils import CryptoUtils, GraphUtils, SimpleCurve, SCALING_FACTOR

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
try:
    from main_fed import global_args
except ImportError:
    global_args = None


def colored_print(message, color='WHITE', use_color=True):
    """
    输出带颜色的文字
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


class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label


def print_client_training_info(client_id, num_neighbors, threshold, local_ep, message, color='WHITE'):
    prefix = f"[客户端 {client_id + 1}] [邻居数: {num_neighbors}] [阈值: {threshold}]"
    if local_ep != -2:
        prefix += f" [轮次: {local_ep}]"
    full_message = f"{prefix} {message}"
    timestamp_log(full_message, color)


class Client:
    def __init__(self, client_id, args, dataset=None, idxs=None):
        self.client_id = client_id
        self.args = args
        self.dataset = dataset
        self.idxs = idxs
        self.ldr_train = None
        if dataset is not None and idxs is not None and len(idxs) > 0:
            self.ldr_train = DataLoader(DatasetSplit(dataset, idxs), batch_size=args.local_bs, shuffle=True)

        # 1. ElGamal 密钥对 (用于加密/ECDH) - 对应论文中的 PK_i, SK_i
        self.sk, self.pk = CryptoUtils.elgamal_keygen()

        # 2. ECDSA 签名密钥对 (用于身份认证) - 对应论文中的 sk_i (signing), pk_i
        self.sign_sk, self.sign_pk = CryptoUtils.generate_signing_keys()

        self.neighbors = []
        self.pairwise_secrets = {}
        self.shared_keys_with_decryptors = {}

        # 保存数据集和索引引用以供后续训练使用
        self.dataset_ref = dataset
        self.idxs_ref = idxs

        # 性能分析计数器
        self.performance_stats = {
            'compute_neighbors_time': [],
            'apply_individual_mask_time': [],  # 注意：这将包含个体掩码和成对掩码的总应用时间
            'encrypt_individual_mask_time': [],
            'encrypt_pairwise_mask_time': [],
            'sign_pairwise_mask_time': [],
            'total_computation_time': []  # [新增] 客户端总计算开销
        }

    def reset_round_stats(self):
        """每轮开始前清空统计数据，确保只计算当前轮次"""
        for key in self.performance_stats:
            self.performance_stats[key] = []

    def train(self, net):
        """
        本地模型训练 - 保持原有逻辑不变
        """
        net.train()
        print_client_training_info(self.client_id + 1, len(self.neighbors), self.args.threshold, -2, "开始本地训练")

        # 复制模型以避免修改全局模型引用
        local_net = copy.deepcopy(net)
        local_net.to(self.args.device)

        optimizer = torch.optim.SGD(local_net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        loss_func = nn.CrossEntropyLoss()

        epoch_loss = []
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                local_net.zero_grad()
                log_probs = local_net(images)
                loss = loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))

        avg_loss = sum(epoch_loss) / len(epoch_loss)
        print_client_training_info(self.client_id + 1, len(self.neighbors), self.args.threshold, -2,
                                   f"完成本地训练，平均损失: {avg_loss:.4f}")
        return local_net.state_dict(), avg_loss

    def train_with_weights(self, weights, args, dataset, idxs):
        """
        使用给定权重和数据进行训练的方法，用于并行处理
        """
        import torch
        from torch.utils.data import DataLoader
        from torch import nn
        import copy
        import numpy as np

        # 创建数据加载器
        class DatasetSplit(Dataset):
            def __init__(self, dataset, idxs):
                self.dataset = dataset
                self.idxs = list(idxs)

            def __len__(self):
                return len(self.idxs)

            def __getitem__(self, item):
                image, label = self.dataset[self.idxs[item]]
                return image, label

        ldr_train = DataLoader(DatasetSplit(dataset, idxs), batch_size=args.local_bs, shuffle=True)

        # 根据模型和数据集类型创建网络
        if args.model == 'cnn' and args.dataset == 'cifar':
            from models.Nets import CNNCifar
            local_net = CNNCifar(args=args).to(args.device)
        elif args.model == 'cnn' and args.dataset == 'mnist':
            from models.Nets import CNNMnist
            local_net = CNNMnist(args=args).to(args.device)
        elif args.model == 'mlp':
            from models.Nets import MLP
            img_size = dataset[0][0].shape
            len_in = 1
            for x in img_size: len_in *= x
            local_net = MLP(dim_in=len_in, dim_hidden=200, dim_out=args.num_classes).to(args.device)
        else:
            sys.exit('错误: 不识别的模型')

        # 加载权重
        local_net.load_state_dict(weights)
        local_net.train()

        optimizer = torch.optim.SGD(local_net.parameters(), lr=args.lr, momentum=args.momentum)
        loss_func = nn.CrossEntropyLoss()

        epoch_loss = []
        for iter in range(args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(ldr_train):
                images, labels = images.to(args.device), labels.to(args.device)
                local_net.zero_grad()
                log_probs = local_net(images)
                loss = loss_func(log_probs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))

        avg_loss = sum(epoch_loss) / len(epoch_loss)
        print_client_training_info(self.client_id + 1, len(self.neighbors), self.args.threshold, -2,
                                   f"完成本地训练，平均损失: {avg_loss:.4f}")
        return local_net.state_dict(), avg_loss

    def parameters_to_vector(self, model_state_dict):
        """将模型参数转换为向量"""
        vec = []
        for k in model_state_dict.keys():
            vec.append(model_state_dict[k].cpu().numpy().flatten())
        return np.concatenate(vec)

    def vector_to_parameters(self, vector, model_template):
        """将向量转换为模型参数"""
        params = {}
        offset = 0
        for k, v in model_template.items():
            v_shape = v.shape
            v_len = v.numel()
            params[k] = vector[offset: offset + v_len].reshape(v_shape)
            offset += v_len
        return params

    def determine_neighbors(self, graph_seed, all_selected_clients):
        """
        确定邻居 (Step 0)
        """
        # [修改] 每一轮第一步操作时，重置本轮统计数据
        self.reset_round_stats()

        # [统计项1] 客户端计算邻居花费的时间
        start_time = time.time()
        all_selected_list = sorted([int(x) for x in all_selected_clients])
        # 使用统一的 GraphUtils 生成图，确保一致性
        graph = GraphUtils.generate_graph(all_selected_list, graph_seed)

        my_id = int(self.client_id)
        if my_id in graph:
            self.neighbors = sorted(graph[my_id])
        else:
            self.neighbors = []
        end_time = time.time()
        self.performance_stats['compute_neighbors_time'].append(end_time - start_time)

    def setup_pairwise_secrets(self, neighbor_pks):
        """
        使用 ECDH 建立成对共享密钥 s_ij
        """
        self.pairwise_secrets = {}
        for nid in self.neighbors:
            if nid in neighbor_pks:
                # compute s_ij = ECDH(sk_i, pk_j)
                shared_key = CryptoUtils.derive_sym_key(self.sk, neighbor_pks[nid])
                self.pairwise_secrets[nid] = shared_key
            else:
                print(f"警告: 客户端 {self.client_id} 缺少邻居 {nid} 的公钥")

    def setup_symmetric_keys(self, decryptor_pks):
        """
        建立与解密器的共享密钥 (用于加密个体掩码分片)
        """
        for d_id, d_pk in decryptor_pks.items():
            if d_id not in self.shared_keys_with_decryptors:
                sym_key = CryptoUtils.derive_sym_key(self.sk, d_pk)
                self.shared_keys_with_decryptors[d_id] = sym_key

    def generate_report(self, param_vector, round_num):
        """
        生成加密报告 (Protocol Step 1)
        严格遵循 Flamingo Paper Figure 13 & Section 6
        """
        print_client_training_info(self.client_id + 1, len(self.neighbors), self.args.threshold, -2, "开始生成加密报告")

        # 转换并缩放模型权重
        masked_vector = (param_vector * SCALING_FACTOR).astype(np.uint64)
        vector_len = len(masked_vector)

        encrypted_seeds = {}  # 存放 E_pk(Point)
        my_id = int(self.client_id)

        # 累计"添加掩码"的总时间 (个体掩码应用 + 成对掩码应用)
        total_mask_apply_time = 0.0

        # ---------------------------------------------------------
        # 1. 个体掩码 (Individual Masking)
        # ---------------------------------------------------------
        my_seed_int = secrets.randbits(64)

        # [统计项2 - 部分A] 应用个体掩码
        t_start_ind_mask = time.time()
        individual_noise = CryptoUtils.prg(my_seed_int, vector_len)
        masked_vector += individual_noise
        t_end_ind_mask = time.time()
        total_mask_apply_time += (t_end_ind_mask - t_start_ind_mask)

        # 使用 Shamir Secret Sharing 分享种子 seed_i
        decryptor_ids = list(sorted(self.shared_keys_with_decryptors.keys()))
        my_seed_shares = CryptoUtils.shamir_share(my_seed_int, self.args.threshold, decryptor_ids)

        encrypted_individual_shares = {}

        # [统计项3] 客户端对自掩码种子加密花费的时间
        start_encrypt_individual = time.time()
        for d_id, share_val in my_seed_shares.items():
            if d_id in self.shared_keys_with_decryptors:
                sym_key = self.shared_keys_with_decryptors[d_id]
                share_bytes = share_val.to_bytes(32, 'big')
                round_bytes = int(round_num).to_bytes(4, 'big')
                payload = share_bytes + round_bytes
                enc_share = CryptoUtils.aes_encrypt(sym_key, payload)
                encrypted_individual_shares[d_id] = enc_share
        end_encrypt_individual = time.time()
        self.performance_stats['encrypt_individual_mask_time'].append(end_encrypt_individual - start_encrypt_individual)

        print_client_training_info(self.client_id + 1, len(self.neighbors), self.args.threshold, -2,
                                   f"应用个体掩码完成")

        # ---------------------------------------------------------
        # 2. 成对掩码 (Pairwise Masking)
        # ---------------------------------------------------------

        # 初始化累计计时器
        total_pairwise_encrypt_time = 0.0  # 用于统计项4
        total_pairwise_sign_time = 0.0  # 用于统计项5

        for nid in self.neighbors:
            neighbor_id = int(nid)
            shared_key = self.pairwise_secrets.get(neighbor_id)
            if shared_key is None:
                continue

            # Step 1 & 2 & 3: PRF, MapToCurve, Hash (这些不包含在加密时间内)
            raw_val_bytes = CryptoUtils.prf(shared_key, round_num)
            try:
                point_P = CryptoUtils.map_to_point(raw_val_bytes)
                point_P_bytes = SimpleCurve.point_to_bytes(point_P)
            except Exception as e:
                print(f"映射错误: {e}")
                continue
            seed_int = CryptoUtils.point_to_hash_seed(point_P_bytes)

            # Step 4: Encrypt Point P using ElGamal
            # [统计项4] 客户端对成对掩码种子加密花费的时间 (累加)
            t0 = time.time()
            c0, c1 = CryptoUtils.elgamal_encrypt(self.args.PK, point_P_bytes)
            t1 = time.time()
            total_pairwise_encrypt_time += (t1 - t0)

            # Step 5: Sign the ciphertext
            # [统计项5] 客户端对成对掩码加密后的密文签名花费的时间 (累加)
            round_bytes = int(round_num).to_bytes(4, 'big')
            seed_msg_to_sign = c0 + c1 + round_bytes

            t2 = time.time()
            seed_sig = CryptoUtils.sign(self.sign_sk, seed_msg_to_sign)
            t3 = time.time()
            total_pairwise_sign_time += (t3 - t2)

            encrypted_seeds[neighbor_id] = {
                'c0': c0,
                'c1': c1,
                'signature': seed_sig
            }

            # Step 6: Apply Pairwise Mask
            # [统计项2 - 部分B] 应用成对掩码 (加入到总掩码时间)
            t_start_pair_mask = time.time()
            noise = CryptoUtils.prg(seed_int, vector_len)
            if my_id < neighbor_id:
                masked_vector += noise
            else:
                masked_vector -= noise
            t_end_pair_mask = time.time()
            total_mask_apply_time += (t_end_pair_mask - t_start_pair_mask)

        # 将本轮的“总”时间只 append 一次到统计列表中
        self.performance_stats['encrypt_pairwise_mask_time'].append(total_pairwise_encrypt_time)
        self.performance_stats['sign_pairwise_mask_time'].append(total_pairwise_sign_time)

        # [统计项2] 记录完整的掩码添加时间 (个体 + 成对)
        self.performance_stats['apply_individual_mask_time'].append(total_mask_apply_time)

        # [新增] 计算客户端本轮总计算开销
        total_time = (sum(self.performance_stats['compute_neighbors_time']) +
                      sum(self.performance_stats['apply_individual_mask_time']) +
                      sum(self.performance_stats['encrypt_individual_mask_time']) +
                      sum(self.performance_stats['encrypt_pairwise_mask_time']) +
                      sum(self.performance_stats['sign_pairwise_mask_time']))
        self.performance_stats['total_computation_time'].append(total_time)

        print_client_training_info(self.client_id + 1, len(self.neighbors), self.args.threshold, -2,
                                   f"应用成对掩码完成")

        return {
            'id': self.client_id,
            'masked_vector': masked_vector,
            'encrypted_seeds': encrypted_seeds,
            'encrypted_individual_shares': encrypted_individual_shares,
            'round_num': round_num
        }


class Decryptor(Client):
    """
    解密器类 (Flamingo Compute Committee)
    """

    def __init__(self, client_id, args, dataset=None, idxs=None):
        super().__init__(client_id, args, dataset, idxs)
        self.sk_share = None  # DKG 私钥分片 x_u
        self.is_decryptor = True
        self.cached_client_keys = {}
        self.pki_directory = {}  # 存储所有客户端的公钥

        # [新增] 解密器性能统计
        self.decryptor_perf_stats = {
            'sign_verify_req_time': [],  # 签名和验证请求花费的时间
            'decrypt_individual_share_time': [],  # 解密自掩码种子花费的时间
            'decrypt_pairwise_seed_time': [],  # 解密成对掩码种子花费的时间
            'total_computation_time': [],  # 解密器总计算开销

            # [新增] 解密器通信开销统计 (Bytes)
            'comm_recv_req': [],  # 1. 接收req请求数据量
            'comm_send_recv_sig': [],  # 2. 收发签名数据量 (发1 + 收N)
            'comm_send_decrypted': [],  # 4. 发送解密后数据量 (自掩码份额+成对掩码明文)
            'comm_total': []  # 6. 总通信开销
        }

        # [修复] 引入本轮累加器，用于在每一轮中累积耗时，而不是每次操作都 append
        self.round_accumulators = {
            'sign_verify_req_time': 0.0,
            'decrypt_individual_share_time': 0.0,
            'decrypt_pairwise_seed_time': 0.0,

            # [新增] 通信开销累加器
            'comm_recv_req': 0,
            'comm_send_recv_sig': 0,
            'comm_send_decrypted': 0
        }

    def reset_round_stats(self):
        """重置统计数据"""
        super().reset_round_stats()
        # 清空统计列表（为下一轮做准备）
        for k in self.decryptor_perf_stats:
            self.decryptor_perf_stats[k] = []
        # [修复] 重置本轮累加器
        for k in self.round_accumulators:
            if isinstance(self.round_accumulators[k], float):
                self.round_accumulators[k] = 0.0
            else:
                self.round_accumulators[k] = 0

    def finalize_round_stats(self):
        """[新增] 计算解密器本轮总计算开销并记录"""
        # [修复] 将本轮累积的总时间 append 到统计列表中，确保和 Client 统计维度一致（每轮一个数据点）
        self.decryptor_perf_stats['sign_verify_req_time'].append(self.round_accumulators['sign_verify_req_time'])
        self.decryptor_perf_stats['decrypt_individual_share_time'].append(
            self.round_accumulators['decrypt_individual_share_time'])
        self.decryptor_perf_stats['decrypt_pairwise_seed_time'].append(
            self.round_accumulators['decrypt_pairwise_seed_time'])

        # 计算总时间
        total_time = (self.round_accumulators['sign_verify_req_time'] +
                      self.round_accumulators['decrypt_individual_share_time'] +
                      self.round_accumulators['decrypt_pairwise_seed_time'])
        self.decryptor_perf_stats['total_computation_time'].append(total_time)

        # [新增] 记录本轮通信开销
        self.decryptor_perf_stats['comm_recv_req'].append(self.round_accumulators['comm_recv_req'])
        self.decryptor_perf_stats['comm_send_recv_sig'].append(self.round_accumulators['comm_send_recv_sig'])
        self.decryptor_perf_stats['comm_send_decrypted'].append(self.round_accumulators['comm_send_decrypted'])

        total_comm = (self.round_accumulators['comm_recv_req'] +
                      self.round_accumulators['comm_send_recv_sig'] +
                      self.round_accumulators['comm_send_decrypted'])
        self.decryptor_perf_stats['comm_total'].append(total_comm)

    def set_dkg_result(self, sk_share: int, group_pk: bytes):
        """设置 DKG 结果: 私钥分片和全局公钥"""
        self.sk_share = sk_share
        self.args.PK = group_pk

    def set_pki_directory(self, pki_directory):
        self.pki_directory = pki_directory

    def get_client_sym_key(self, client_id, client_pk):
        if client_id not in self.cached_client_keys:
            key = CryptoUtils.derive_sym_key(self.sk, client_pk)
            self.cached_client_keys[client_id] = key
        return self.cached_client_keys[client_id]

    def _canonicalize_req(self, req_data):
        """规范化请求数据以进行签名验证"""
        canon_dict = {
            'r': req_data['round_num'],
            'on': sorted(req_data['online_clients']),
            'off': sorted(req_data['offline_clients']),
            's': req_data['graph_seed']
        }
        return json.dumps(canon_dict, sort_keys=True).encode()

    def sign_reconstruction_request(self, req_data):
        """对重构请求进行签名 (Step 3)"""

        # [通信开销] 1. 接收req请求
        req_bytes = self._canonicalize_req(req_data)
        self.round_accumulators['comm_recv_req'] += len(req_bytes)

        # [统计项1 - 部分A] 签名请求花费的时间
        start_time = time.time()
        msg = req_bytes  # 已在上面计算
        signature = CryptoUtils.sign(self.sign_sk, msg)
        end_time = time.time()
        # [修复] 累加到本轮累加器，而不是直接 append
        self.round_accumulators['sign_verify_req_time'] += (end_time - start_time)

        # [通信开销] 2. 发送req签名
        if signature:
            self.round_accumulators['comm_send_recv_sig'] += len(signature)

        return signature

    def verify_and_decrypt(self, req_data, peer_signatures,
                           share_payload, req_type, target_client_id, client_pk=None):
        """
        验证并执行部分解密
        """
        # [通信开销] 1. 接收req请求 (这里是作为参数传入，模拟接收)
        # 注意：实际上一次Verify请求可能只传一次req，但在模拟中每次调用都传了。
        # 为了精确统计，如果是同一次Request的多次调用，应该避免重复计算req大小？
        # 但在Flamingo协议中，解密者对每个share进行解密时，都需要context。
        # 这里假设Server打包发送一次Req和所有Signatures，然后发送一堆shares。
        # 简化起见，我们假设每次调用都携带Req信息（最坏情况），或者认为Req在Round开始时广播一次。
        # 鉴于 sign_reconstruction_request 已经计算了一次 req 接收，这里 verify_and_decrypt
        # 通常是在 Server 收集完签名后发回给 Decryptor 的。所以这里确实是 "Receiving Req + Signatures"。
        req_bytes = self._canonicalize_req(req_data)
        self.round_accumulators['comm_recv_req'] += len(req_bytes)

        # [通信开销] 2. 接收其他解密者的req签名
        sig_total_bytes = 0
        if peer_signatures:
            for s in peer_signatures.values():
                sig_total_bytes += len(s)
        self.round_accumulators['comm_send_recv_sig'] += sig_total_bytes

        # [统计项1 - 部分B] 验证请求（共识+图）花费的时间
        t_start_verify = time.time()

        # 1. 验证共识 (Verification of Consensus)
        # 确保足够多的解密器同意这个图视图
        valid_signatures = 0
        msg_to_verify = req_bytes

        for peer_id, sig in peer_signatures.items():
            if peer_id not in self.pki_directory: continue
            peer_sign_pk = self.pki_directory[peer_id]
            if CryptoUtils.verify(peer_sign_pk, msg_to_verify, sig):
                valid_signatures += 1

        L = self.args.num_decryptors
        l = (L - 1) // 3
        consensus_threshold = 2 * l + 1  # 2/3 多数派

        if valid_signatures < consensus_threshold:
            t_end_verify = time.time()
            # [修复] 累加到本轮累加器
            self.round_accumulators['sign_verify_req_time'] += (t_end_verify - t_start_verify)
            return None

        # 2. 验证图属性 (Graph Verification)
        all_involved = req_data['online_clients'] + req_data['offline_clients']
        graph = GraphUtils.generate_graph(all_involved, req_data['graph_seed'])
        if not GraphUtils.check_connectivity(graph, req_data['online_clients']):
            t_end_verify = time.time()
            # [修复] 累加到本轮累加器
            self.round_accumulators['sign_verify_req_time'] += (t_end_verify - t_start_verify)
            return None

        t_end_verify = time.time()
        # [修复] 累加到本轮累加器
        self.round_accumulators['sign_verify_req_time'] += (t_end_verify - t_start_verify)

        # 3. 执行解密操作 (Decryption)

        if req_type == 'individual':
            # ------------------------------------------------
            # Case A: 恢复个体掩码 (Individual Mask)
            # 使用 AES 解密得到 Shamir Share
            # ------------------------------------------------
            # [统计项2] 解密自掩码种子花费的时间
            t_start_dec = time.time()

            if client_pk is None:
                # [修复] 累加
                self.round_accumulators['decrypt_individual_share_time'] += (time.time() - t_start_dec)
                return None

            sym_key = self.get_client_sym_key(target_client_id, client_pk)

            try:
                decrypted_bytes = CryptoUtils.aes_decrypt(sym_key, share_payload)
            except Exception:
                # [修复] 累加
                self.round_accumulators['decrypt_individual_share_time'] += (time.time() - t_start_dec)
                return None

            # 验证 payload 结构: 32 bytes share + 4 bytes round
            if len(decrypted_bytes) != 36:
                # [修复] 累加
                self.round_accumulators['decrypt_individual_share_time'] += (time.time() - t_start_dec)
                return None

            share_bytes = decrypted_bytes[:32]
            round_bytes = decrypted_bytes[32:]
            decrypted_round = int.from_bytes(round_bytes, 'big')

            # 防重放检查
            if decrypted_round != req_data['round_num']:
                # [修复] 累加
                self.round_accumulators['decrypt_individual_share_time'] += (time.time() - t_start_dec)
                return None

            result = int.from_bytes(share_bytes, 'big')

            # [通信开销] 4. 发送解密后的自掩码份额 (32 bytes for int share)
            # 这里result是int，通常Shamir share是32字节
            self.round_accumulators['comm_send_decrypted'] += 32

            # [修复] 累加
            self.round_accumulators['decrypt_individual_share_time'] += (time.time() - t_start_dec)
            return result

        elif req_type == 'pairwise':
            # ------------------------------------------------
            # Case B: 恢复成对掩码 (Pairwise Mask)
            # 使用 ElGamal 部分解密
            # ------------------------------------------------
            # [统计项3] 解密成对掩码种子花费的时间
            t_start_dec = time.time()

            signature = share_payload.get('signature')
            c0 = share_payload['c0']
            c1 = share_payload['c1']

            if target_client_id not in self.pki_directory:
                # [修复] 累加
                self.round_accumulators['decrypt_pairwise_seed_time'] += (time.time() - t_start_dec)
                return None

            real_client_sign_pk = self.pki_directory[target_client_id]

            # 严格验证签名: c0 || c1 || round (这里签名验证也算是解密前置检查的一部分，但为了简单，计入解密过程或忽略不计)
            round_bytes = int(req_data['round_num']).to_bytes(4, 'big')
            msg_to_verify_seed = c0 + c1 + round_bytes

            if not CryptoUtils.verify(real_client_sign_pk, msg_to_verify_seed, signature):
                # print(f"解密器 {self.client_id} 安全警报: 客户端 {target_client_id} 的成对种子签名无效！")
                # [修复] 累加
                self.round_accumulators['decrypt_pairwise_seed_time'] += (time.time() - t_start_dec)
                return None

            # 核心修改: 执行 ElGamal 部分解密
            # 计算 Partial Share = sk_share * C0
            # 返回点字节 (Point Bytes)
            try:
                partial_decryption_share = CryptoUtils.elgamal_decrypt_scalar_share(self.sk_share, c0)

                # [通信开销] 4. 发送解密后的成对掩码明文 (Point Bytes)
                if partial_decryption_share:
                    self.round_accumulators['comm_send_decrypted'] += len(partial_decryption_share)

                # [修复] 累加
                self.round_accumulators['decrypt_pairwise_seed_time'] += (time.time() - t_start_dec)
                return partial_decryption_share
            except Exception as e:
                # print(f"部分解密失败: {e}")
                # [修复] 累加
                self.round_accumulators['decrypt_pairwise_seed_time'] += (time.time() - t_start_dec)
                return None

        return None