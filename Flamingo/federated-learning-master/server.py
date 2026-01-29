# server.py
# !/usr/bin/env python
# -*- coding: utf-8 -*-
"""服务器模块，实现了联邦学习服务器的核心功能"""

import torch
import numpy as np
import copy
import hashlib
import math
import datetime
import os
import time  # [新增] 导入time模块用于计时
from crypto_utils import CryptoUtils, DistributedKeyGeneration, GraphUtils, SCALING_FACTOR
from client import Decryptor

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


def print_server_info(neighbors_count, threshold, round_num, step_desc):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_message = f"[{timestamp}] 服务器: 轮次 {round_num + 1} | {step_desc}"
    colored_print(formatted_message, 'WHITE')


def print_setup_info(num_decryptors, threshold, epsilon):
    timestamp_log(f"设置信息: 解密器数量={num_decryptors}, 解密阈值={threshold}, 图稀疏性参数={epsilon}")


class Server:
    """联邦学习服务器类"""

    def __init__(self, args, num_users):
        self.args = args
        self.num_users = num_users
        self.client_pks = {}  # 存储客户端加密公钥 (ElGamal)
        self.client_sign_pks = {}  # 存储客户端签名公钥 (ECDSA)
        self.PK = None
        self.secret_shares = None
        self.decryptors = {}
        self.last_graph_seed = None

        # [新增] 服务器性能统计字典
        self.server_perf_stats = {
            'aggregate_time': [],  # 1. 聚合梯度时间
            'construct_req_time': [],  # 2. 构造req请求时间
            'reconstruct_individual_seed_time': [],  # 3. 恢复自掩码种子时间
            'decrypt_pairwise_seed_time': [],  # 4. 解密成对掩码种子时间 (ElGamal Combine)
            'compute_individual_mask_time': [],  # 5. 计算完整自掩码时间 (PRG)
            'compute_pairwise_mask_time': [],  # 6. 计算完整成对掩码时间 (PRG)
            'unmask_aggregate_time': [],   # [新增] 7. 服务器聚合去掩码后的梯度计算开销
            'total_computation_time': []  # 服务器总计算开销
        }

    def register_client(self, client):
        """
        注册客户端，存储其公钥
        """
        self.client_pks[client.client_id] = client.pk
        self.client_sign_pks[client.client_id] = client.sign_pk

    def setup(self, decryptor_ids, all_clients):
        timestamp_log(f"服务器设置：初始化 {len(decryptor_ids)} 个解密器 (阈值: {self.args.threshold})")
        self.decryptors = {}
        for d_id in decryptor_ids:
            client_obj = all_clients[d_id]
            if not isinstance(client_obj, Decryptor):
                new_decryptor = Decryptor(d_id, client_obj.args,
                                          getattr(client_obj, 'dataset', None),
                                          getattr(client_obj, 'ldr_train',
                                                  None).dataset.idxs if client_obj.ldr_train else None)
                # 复制原有的加密密钥
                new_decryptor.sk = client_obj.sk
                new_decryptor.pk = client_obj.pk
                # 复制原有的签名密钥
                new_decryptor.sign_sk = client_obj.sign_sk
                new_decryptor.sign_pk = client_obj.sign_pk

                new_decryptor.neighbors = client_obj.neighbors
                new_decryptor.pairwise_secrets = client_obj.pairwise_secrets
                all_clients[d_id] = new_decryptor
                self.decryptors[d_id] = new_decryptor
            else:
                self.decryptors[d_id] = client_obj

        # 将所有客户端的签名公钥目录分发给所有解密器 (模拟 PKI)
        timestamp_log("服务器设置：分发 PKI 目录给解密器")
        pki_directory = self.client_sign_pks.copy()
        for d in self.decryptors.values():
            d.set_pki_directory(pki_directory)

        timestamp_log(f"服务器设置：运行DKG协议 (解密器数量: {len(decryptor_ids)}, 阈值: {self.args.threshold})")
        dkg = DistributedKeyGeneration(decryptor_ids, self.args.threshold)
        pk_global, secret_shares, qual_set = dkg.run_dkg()
        self.PK = pk_global
        self.secret_shares = secret_shares

        timestamp_log(f"服务器设置：分发密钥分片给 {len(qual_set)} 个合格解密器")
        for d_id in qual_set:
            if d_id in self.decryptors:
                self.decryptors[d_id].set_dkg_result(secret_shares[d_id], pk_global)

    def select_clients(self, round_num, num_clients):
        return np.random.choice(range(self.num_users), num_clients, replace=False)

    def generate_graph_seed(self, round_num):
        seed_str = f"server_round_{round_num}"
        self.last_graph_seed = CryptoUtils.hash_to_int(seed_str)
        return self.last_graph_seed

    def reconstruct_graph_locally(self, selected_clients, graph_seed):
        # 委托给 CryptoUtils 中的 GraphUtils，保持一致性
        return GraphUtils.generate_graph(selected_clients, graph_seed)

    def parameters_to_vector(self, model_state_dict):
        vec = []
        for k in model_state_dict.keys():
            vec.append(model_state_dict[k].cpu().numpy().flatten())
        return np.concatenate(vec)

    def vector_to_parameters(self, vector, model_template):
        params = {}
        offset = 0
        for k, v in model_template.items():
            v_shape = v.shape
            v_len = v.numel()
            params[k] = vector[offset: offset + v_len].reshape(v_shape)
            offset += v_len
        return params

    def parameters_to_vector(self, model_state_dict):
        """将模型参数转换为向量"""
        vec = []
        for k in model_state_dict.keys():
            vec.append(model_state_dict[k].cpu().numpy().flatten())
        return np.concatenate(vec)

    def aggregate_reports(self, reports, current_round_num):
        print_server_info(0, self.args.threshold, current_round_num, f"开始聚合 {len(reports)} 个客户端报告")
        if not reports:
            print_server_info(0, self.args.threshold, current_round_num, "没有收到任何报告，聚合失败")
            return None, []

        valid_reports = {}
        online_clients = []
        first_valid_vec = None
        invalid_count = 0

        for cid, rep in reports.items():
            client_id = int(cid)

            if client_id not in self.client_sign_pks:
                continue

            masked_vec = rep['masked_vector']
            rep_round = rep.get('round_num', -1)

            if rep_round != current_round_num:
                invalid_count += 1
                continue

            valid_reports[client_id] = rep
            online_clients.append(client_id)
            if first_valid_vec is None: first_valid_vec = masked_vec

        if not valid_reports:
            print_server_info(0, self.args.threshold, current_round_num, "没有有效的报告，聚合失败")
            return None, []

        # [计时开始] 1. 服务器对加掩码后的梯度进行聚合
        t_start_agg = time.time()

        total_vec = np.zeros(len(first_valid_vec), dtype=np.uint64)
        for cid, rep in valid_reports.items():
            total_vec += rep['masked_vector']

        # [计时结束]
        t_end_agg = time.time()
        self.server_perf_stats['aggregate_time'].append(t_end_agg - t_start_agg)

        print_server_info(0, self.args.threshold, current_round_num,
                          f"聚合完成，在线客户端: {len(online_clients)}, 无效报告: {invalid_count}")

        return total_vec, online_clients

    def cross_check_and_reconstruct(self, reports, selected_clients, graph_seed, dropout_decryptors=None):
        """
        服务器交叉检查和重构
        增加了 dropout_decryptors 参数来模拟解密者掉线
        """
        if not reports:
            return None

        # 初始化本轮的计时累加器
        t_rec_ind_seed = 0.0  # 3. 恢复自掩码种子累计时间
        t_comp_ind_mask = 0.0  # 5. 计算完整自掩码累计时间
        t_rec_pair_seed = 0.0  # 4. 解密成对掩码种子累计时间
        t_comp_pair_mask = 0.0  # 6. 计算完整成对掩码累计时间

        # 如果没有传入掉线解密者列表，默认为空
        if dropout_decryptors is None:
            dropout_decryptors = []

        first_rep = list(reports.values())[0]
        current_round_num = first_rep['round_num']

        L = len(self.decryptors)
        l = (L - 1) // 3
        consensus_threshold = 2 * l + 1
        reconstruction_threshold = self.args.threshold

        print_server_info(0, reconstruction_threshold, current_round_num,
                          f"开始安全重构 (共识阈值: {consensus_threshold}, 重构阈值: {reconstruction_threshold})")

        if len(dropout_decryptors) > 0:
            print_server_info(0, reconstruction_threshold, current_round_num,
                              f"模拟场景：{len(dropout_decryptors)} 个解密者掉线，将不参与签名和解密。")

        online_clients = sorted([int(k) for k in reports.keys()])
        all_involved = sorted([int(k) for k in selected_clients])
        offline_clients = sorted(list(set(all_involved) - set(online_clients)))

        # [计时开始] 2. 服务器构造req请求花费的时间
        t_start_req = time.time()
        req_data = {
            'round_num': current_round_num,
            'online_clients': online_clients,
            'offline_clients': offline_clients,
            'graph_seed': graph_seed
        }
        # [计时结束] (仅计算构造数据结构的时间)
        t_end_req = time.time()
        self.server_perf_stats['construct_req_time'].append(t_end_req - t_start_req)

        # Step 1: 交叉检查阶段 (Cross-check)
        decryptor_signatures = {}
        for d_id, decryptor in self.decryptors.items():
            # 关键修改：如果解密者在掉线名单中，则跳过（模拟掉线）
            if d_id in dropout_decryptors:
                continue

            try:
                sig = decryptor.sign_reconstruction_request(req_data)
                if sig:
                    decryptor_signatures[d_id] = sig
            except Exception as e:
                pass

        if len(decryptor_signatures) < consensus_threshold:
            print_server_info(0, reconstruction_threshold, current_round_num,
                              f"解密者签名不足 ({len(decryptor_signatures)} < {consensus_threshold})，重构中止 (SIMULATED DROPOUT)")
            # 即使失败也要记录0或当前已消耗时间，这里因为流程中断，append 0 或者保持现状
            # 为了数据对齐，我们填补0
            self.server_perf_stats['reconstruct_individual_seed_time'].append(0)
            self.server_perf_stats['compute_individual_mask_time'].append(0)
            self.server_perf_stats['decrypt_pairwise_seed_time'].append(0)
            self.server_perf_stats['compute_pairwise_mask_time'].append(0)
            return None

        # Step 2: 重构阶段 (Reconstruction)
        graph = self.reconstruct_graph_locally(selected_clients, graph_seed)
        correction_vec = np.zeros_like(first_rep['masked_vector'], dtype=np.uint64)
        vec_len = len(correction_vec)
        processed_individual = 0

        # --- 恢复在线用户个体掩码 (Int Shares) ---
        for u in online_clients:
            u_int = int(u)
            report = reports[u_int]
            u_pk = self.client_pks[u_int]
            shares = []

            for d_id, decryptor in self.decryptors.items():
                # 关键修改：如果解密者在掉线名单中，则跳过
                if d_id in dropout_decryptors:
                    continue

                if d_id in report['encrypted_individual_shares']:
                    enc_share = report['encrypted_individual_shares'][d_id]
                    try:
                        val = decryptor.verify_and_decrypt(
                            req_data=req_data,
                            peer_signatures=decryptor_signatures,
                            share_payload=enc_share,
                            req_type='individual',
                            target_client_id=u_int,
                            client_pk=u_pk
                        )
                        if val is not None:
                            shares.append((d_id, val))
                    except Exception:
                        pass

            if len(shares) >= reconstruction_threshold:
                # [计时] 3. 恢复自掩码种子花费的时间
                t0 = time.time()
                seed_int = CryptoUtils.shamir_reconstruct(shares[:reconstruction_threshold])
                t1 = time.time()
                t_rec_ind_seed += (t1 - t0)

                # [计时] 5. 用自掩码种子通过PRG计算完整自掩码花费的时间
                t2 = time.time()
                correction_vec += CryptoUtils.prg(seed_int, vec_len)
                t3 = time.time()
                t_comp_ind_mask += (t3 - t2)

                processed_individual += 1
            else:
                pass  # Fail silently or log

        print_server_info(0, reconstruction_threshold, current_round_num,
                          f"在线用户个体掩码恢复完成，处理: {processed_individual}/{len(online_clients)}")

        # --- 恢复掉线用户成对掩码 (Point Shares -> Point -> Hash) ---
        if offline_clients:
            print_server_info(0, reconstruction_threshold, current_round_num,
                              f"开始恢复 {len(offline_clients)} 个掉线用户的成对掩码")
            reconstructed_seeds = {}
            processed_pairs = 0
            for u in online_clients:
                u_int = int(u)
                neighbors = graph.get(u_int, [])

                for v in neighbors:
                    v_int = int(v)
                    if v_int in offline_clients:
                        pair_key = tuple(sorted((u_int, v_int)))
                        if pair_key in reconstructed_seeds:
                            seed_int = reconstructed_seeds[pair_key]
                        else:
                            if v_int not in reports[u_int]['encrypted_seeds']:
                                continue

                            enc_seed_data = reports[u_int]['encrypted_seeds'][v_int]
                            # enc_seed_data keys: 'c0', 'c1', 'signature'

                            shares = []  # List of (d_id, partial_point_bytes)
                            for d_id, decryptor in self.decryptors.items():
                                # 关键修改：如果解密者在掉线名单中，则跳过
                                if d_id in dropout_decryptors:
                                    continue

                                try:
                                    # 返回的是 Point bytes (Share)
                                    val_point_bytes = decryptor.verify_and_decrypt(
                                        req_data=req_data,
                                        peer_signatures=decryptor_signatures,
                                        share_payload=enc_seed_data,
                                        req_type='pairwise',
                                        target_client_id=u_int
                                    )
                                    if val_point_bytes is not None:
                                        shares.append((decryptor.client_id, val_point_bytes))
                                except Exception:
                                    pass

                            if len(shares) >= reconstruction_threshold:
                                # 1. 组合恢复出点 M = C1 - s*C0
                                try:
                                    # [计时] 4. 对成对掩码种子密文进行解密花费的时间 (组合 + 映射到Hash)
                                    t0 = time.time()
                                    M_point_bytes = CryptoUtils.elgamal_combine_decryption(
                                        shares[:reconstruction_threshold],
                                        reconstruction_threshold,
                                        enc_seed_data['c1']  # Pass C1
                                    )
                                    # 2. Hash(M) -> seed
                                    seed_int = CryptoUtils.point_to_hash_seed(M_point_bytes)
                                    t1 = time.time()
                                    t_rec_pair_seed += (t1 - t0)

                                    reconstructed_seeds[pair_key] = seed_int
                                    processed_pairs += 1
                                except Exception as e:
                                    timestamp_error(f"重构 {u_int}-{v_int} 对时出错: {e}")
                                    continue
                            else:
                                continue

                        # 应用掩码消除 (逻辑不变)
                        # [计时] 6. 用成对掩码种子通过PRG计算完整成对掩码花费的时间
                        t2 = time.time()
                        noise = CryptoUtils.prg(seed_int, vec_len)
                        if u_int < v_int:
                            correction_vec += noise
                        else:
                            correction_vec -= noise
                        t3 = time.time()
                        t_comp_pair_mask += (t3 - t2)

            print_server_info(0, reconstruction_threshold, current_round_num,
                              f"掉线用户成对掩码恢复完成，处理: {processed_pairs} 个连接")
        else:
            print_server_info(0, reconstruction_threshold, current_round_num, "没有掉线用户，无需恢复成对掩码")

        # 将本轮统计结果存入字典
        self.server_perf_stats['reconstruct_individual_seed_time'].append(t_rec_ind_seed)
        self.server_perf_stats['compute_individual_mask_time'].append(t_comp_ind_mask)
        self.server_perf_stats['decrypt_pairwise_seed_time'].append(t_rec_pair_seed)
        self.server_perf_stats['compute_pairwise_mask_time'].append(t_comp_pair_mask)

        # [修改] 这里不再计算 Total Computation Time，推迟到 compute_unmask_and_update_model 中计算

        print_server_info(0, reconstruction_threshold, current_round_num, "安全重构过程完成")
        return correction_vec

    def compute_unmask_and_update_model(self, masked_sum, mask_correction, online_clients_list, w_locals_template, net_glob, w_glob):
        """
        [新增] 7. 服务器聚合去掩码后的梯度计算开销 (unmask_aggregate_time)
        并在此处汇总 Total Computation Time
        """
        t_start = time.time()

        # 逻辑从 main_fed.py 移过来
        # 有限域反量化
        real_sum_int = masked_sum - mask_correction
        real_sum_float = real_sum_int.view(np.int64).astype(np.float64)
        real_sum_vec = real_sum_float / SCALING_FACTOR

        # 向量转回参数
        aggregated_params = self.vector_to_parameters(real_sum_vec, w_locals_template)
        online_count = len(online_clients_list)

        # 更新全局参数
        if online_count > 0:
            for k in w_glob.keys():
                updated_param = torch.from_numpy(aggregated_params[k]).float().to(self.args.device)
                w_glob[k] = updated_param / online_count
        net_glob.load_state_dict(w_glob)

        t_end = time.time()
        # 记录反量化时间
        self.server_perf_stats['unmask_aggregate_time'].append(t_end - t_start)

        # [新增] 计算服务器本轮总计算开销 (包含所有步骤)
        def get_last(key):
            return self.server_perf_stats[key][-1] if self.server_perf_stats[key] else 0

        total_time = (get_last('aggregate_time') +
                      get_last('construct_req_time') +
                      get_last('reconstruct_individual_seed_time') +
                      get_last('decrypt_pairwise_seed_time') +
                      get_last('compute_individual_mask_time') +
                      get_last('compute_pairwise_mask_time') +
                      get_last('unmask_aggregate_time')) # 加入这一项

        self.server_perf_stats['total_computation_time'].append(total_time)