# import random
# import numpy as np
# import torch
# from typing import Dict, List
#
#
# class NoiseManager:
#     def __init__(self, num_clients: int, args=None):
#         self.n = num_clients
#         self.args = args
#         self._set_seeds()  # 初始化随机种子
#
#         # 生成全局λ值
#         self.lambda_0 = random.randint(1, num_clients)
#         self.lambda_1 = random.randint(1, num_clients)
#
#     def _set_seeds(self):
#         """设置随机种子保证可复现性"""
#         torch.manual_seed(42)
#         np.random.seed(42)
#         random.seed(42)
#
#     def generate_round_noise(self, selected_clients: List[int]) -> Dict:
#         """返回全局λ值和选中客户端列表"""
#         return {
#             'lambda_0': self.lambda_0,
#             'lambda_1': self.lambda_1,
#             'selected_clients': selected_clients
#         }

import random
import numpy as np
import torch
from typing import Dict, List, Any
import hashlib


class NoiseManager:
    def __init__(self, num_clients: int, public_keys: Dict[int, Any], args=None):
        self.n = num_clients
        self.args = args
        self.public_keys = public_keys
        self._set_seeds()  # 初始化随机种子

        # 生成全局λ值
        self.lambda_0 = random.randint(1, num_clients)
        self.lambda_1 = random.randint(1, num_clients)

        # 生成随机数k1, k2和哈希函数
        self.k1 = random.getrandbits(256)
        self.k2 = random.getrandbits(256)

        # 计算所有客户端的u_i
        self.client_u_values = {}
        for client_id in public_keys:
            if client_id >= num_clients:  # 跳过服务器
                continue
            pk_bytes = str(public_keys[client_id]).encode()
            # 计算u_i^1 = H1(k1 || pk_i)
            h1 = hashlib.sha256()
            h1.update(str(self.k1).encode() + pk_bytes)
            u_i1 = int(h1.hexdigest(), 16)

            # 计算u_i^2 = H2(k2 || pk_i)
            h2 = hashlib.sha256()
            h2.update(str(self.k2).encode() + pk_bytes)
            u_i2 = int(h2.hexdigest(), 16)

            self.client_u_values[client_id] = u_i1 + u_i2

    def _set_seeds(self):
        """设置随机种子保证可复现性"""
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)

    def generate_round_noise(self, selected_clients: List[int]) -> Dict:
        """返回全局λ值和选中客户端列表"""
        return {
            'lambda_0': self.lambda_0,
            'lambda_1': self.lambda_1,
            'selected_clients': selected_clients,
            'k1': self.k1,
            'k2': self.k2,
            'client_u_values': {cid: self.client_u_values[cid] for cid in selected_clients}
        }