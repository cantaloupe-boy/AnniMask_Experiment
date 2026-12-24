# import torch
# import numpy as np
# from typing import Dict, List, Any, Tuple, Set
# from .crypto_utils import LinearHomomorphicHash, CryptoUtils
# from decimal import Decimal, getcontext
#
# class FLServer:
#     """联邦学习服务器类，负责客户端数据聚合和验证"""
#
#     def __init__(self, server_id: int, private_key, public_keys: Dict[int, Any],
#                  noise_diffs: Dict[str, List[torch.Tensor]], hash_params: Dict[str, Any],
#                  model_dim: Dict[str, Tuple[int, ...]]):
#         """
#         初始化服务器
#
#         参数:
#             server_id: 服务器ID
#             private_key: 服务器私钥
#             public_keys: 所有客户端和服务器的公钥字典
#             noise_diffs: 各层的噪声差异数据(noise1-noise2)
#             hash_params: 哈希函数参数 {'prime': p, 'generator': g}
#             model_dim: 模型各层的维度信息
#         """
#         self.server_id = server_id
#         self.private_key = private_key
#         self.public_keys = public_keys
#         self.noise_diffs = noise_diffs
#
#         # 为每层初始化线性同态哈希函数
#         self.hash_funcs = {
#             layer: LinearHomomorphicHash(
#                 hash_params['prime'],
#                 hash_params['generator'],
#                 int(np.prod(shape))  # 计算该层参数的总维度
#             ) for layer, shape in model_dim.items()
#         }
#
#         # 存储客户端梯度数据 {client_id: {layer: tensor}}
#         self.client_gradients = {}
#
#         # 存储在线客户端ID集合
#         self.online_clients = set()
#
#         # 存储聚合结果
#         self.aggregated_result = None
#         self.crypto_utils = CryptoUtils()
#
#     def _verify_signature(self, public_key, message: bytes, signature: bytes) -> bool:
#         """内部签名验证方法"""
#         try:
#             return self.crypto_utils.verify_signature(public_key, message, signature)
#         except Exception as e:
#             print(f"签名验证错误: {str(e)}")
#             return False
#
#     def receive_client_data(self, client_id: int, gradients: Dict[str, torch.Tensor]) -> bool:
#         """
#         接收并存储客户端上传的梯度数据
#
#         参数:
#             client_id: 客户端ID
#             gradients: 客户端上传的梯度数据 {layer: tensor}
#
#         返回:
#             bool: 是否成功接收数据
#         """
#         # 检查梯度层结构是否一致
#         if self.client_gradients and set(gradients.keys()) != set(
#                 self.client_gradients[next(iter(self.client_gradients))].keys()):
#             raise ValueError("客户端上传的梯度层不匹配")
#
#         self.client_gradients[client_id] = gradients
#         self.online_clients.add(client_id)
#         return True
#
#     def get_online_clients(self) -> Set[int]:
#         """获取当前在线客户端集合的副本"""
#         return self.online_clients.copy()
#
#     def compute_compensation_noise(self, selected_clients: Set[int], dropped_clients: Set[int]):
#         """简化版本，不再计算补偿噪声"""
#         return {}
#
#     def aggregate_params(self, client_ids: List[int]) -> Dict[str, torch.Tensor]:
#         if not client_ids:
#             raise ValueError("客户端列表不能为空")
#
#         aggregated = {}
#         first_client = client_ids[0]
#         if first_client not in self.client_gradients:
#             raise ValueError(f"客户端 {first_client} 数据不存在")
#
#         for layer in self.client_gradients[first_client]:
#             param_sum = torch.zeros_like(self.client_gradients[first_client][layer])
#             for cid in client_ids:
#                 if cid not in self.client_gradients:
#                     raise ValueError(f"客户端 {cid} 数据不存在")
#                 param_sum += self.client_gradients[cid][layer]
#             aggregated[layer] = param_sum
#         return aggregated
#
#     def prepare_aggregation_proof(self, client_ids: List[int], broadcast_data: Dict[int, Dict]) -> Tuple[
#         Dict[str, int], Dict[str, bytes]]:
#         is_server1 = (self.server_id == len(self.public_keys) - 2)
#
#         aggregated = self.aggregate_params(client_ids)
#
#         agg_hashes = {
#             layer: self.hash_funcs[layer](param)
#             for layer, param in aggregated.items()
#         }
#
#         agg_signatures = {
#             layer: self.crypto_utils.sign_data(
#                 self.private_key,
#                 f"{self.server_id}:{layer}:{h}".encode()
#             )
#             for layer, h in agg_hashes.items()
#         }
#
#         self.aggregated_result = {
#             'params': aggregated,
#             'online_clients': len(client_ids)
#         }
#
#         return agg_hashes, agg_signatures
#
#     def verify_aggregation(self, client_ids: List[int], broadcast_data: Dict[int, Dict],
#                            peer_hashes: Dict[str, int], peer_signatures: Dict[str, bytes]) -> bool:
#         print(f"[Server {self.server_id}] 开始完整性验证...")
#         is_server1 = (self.server_id == len(self.public_keys) - 2)
#
#         # ===== 第一步：验证客户端签名 =====
#         print("验证在线客户端的签名...")
#         valid_client_ids = []  # 实际通过验证的客户端
#         for cid in client_ids:
#             client_data = broadcast_data.get(cid, {})
#             if not client_data:
#                 print(f"客户端 {cid} 无广播数据")
#                 continue  # 跳过无效客户端但继续验证其他客户端
#
#             layer_verified = True
#             for layer in peer_hashes:
#                 try:
#                     sig_field = 'sig1' if is_server1 else 'sig2'
#                     hash_field = 'h1' if is_server1 else 'h2'
#                     sig_data = f"{cid}:{layer}:{client_data['layers'][layer][hash_field]}".encode()
#
#                     if not self._verify_signature(
#                             self.public_keys[cid],
#                             sig_data,
#                             client_data['layers'][layer][sig_field]
#                     ):
#                         print(f"客户端 {cid} 层 {layer} 签名验证失败")
#                         layer_verified = False
#                         break
#                 except Exception as e:
#                     print(f"客户端 {cid} 签名验证异常: {str(e)}")
#                     layer_verified = False
#                     break
#
#             if layer_verified:
#                 valid_client_ids.append(cid)
#
#         if not valid_client_ids:
#             print("⚠️ 无有效客户端数据通过验证")
#             return False
#
#         # ===== 第二步：验证对等服务器签名 =====
#         print("验证对等服务器的签名...")
#         peer_id = len(self.public_keys) - 2 if not is_server1 else len(self.public_keys) - 1
#         for layer in peer_hashes:
#             sig_data = f"{peer_id}:{layer}:{peer_hashes[layer]}".encode()
#             if not self._verify_signature(self.public_keys[peer_id], sig_data, peer_signatures[layer]):
#                 print(f"对等服务器 {peer_id} 层 {layer} 签名验证失败")
#                 return False
#
#         # ===== 第三步：哈希一致性验证 =====
#         print("验证对等服务器聚合梯度完整性...")
#         for layer in peer_hashes:
#             hash_field = 'h2' if is_server1 else 'h1'
#             prime = Decimal(self.hash_funcs[layer].prime)
#
#             sum_hash = Decimal(0)
#             for cid in valid_client_ids:
#                 client_hash = Decimal(broadcast_data[cid]['layers'][layer][hash_field])
#                 sum_hash = (sum_hash + client_hash) % prime
#
#             server_hash = Decimal(peer_hashes[layer])
#             diff = abs(sum_hash - server_hash)
#
#             if diff > Decimal(1000000):  # 使用Decimal比较
#                 print(f"层 {layer} 哈希验证失败 (sum:{sum_hash} vs server:{server_hash}, diff:{diff})")
#                 return False
#
#         print("所有验证通过!")
#         return True
#
#     def finalize_aggregation(self,
#                              compensation_noise: Dict[str, torch.Tensor],
#                              peer_signatures: Dict[str, bytes],
#                              verification_passed: bool = True) -> Dict:
#         if not self.aggregated_result:
#             raise RuntimeError("无可用聚合结果")
#
#         if not verification_passed:
#             return {'verification_passed': False}
#
#         return {
#             'params': self.aggregated_result['params'],
#             'compensation_noise': compensation_noise,
#             'online_clients': self.aggregated_result['online_clients'],
#             'signatures': peer_signatures,
#             'verification_passed': True
#         }
import hashlib

import torch
import numpy as np
from typing import Dict, List, Any, Tuple, Set
from .crypto_utils import LinearHomomorphicHash, CryptoUtils
from decimal import Decimal, getcontext
import loguru

class FLServer:
    """联邦学习服务器类，负责客户端数据聚合和验证"""
    def __init__(self, server_id: int, private_key, public_keys: Dict[int, Any],
                 noise_diffs: Dict[str, List[torch.Tensor]], hash_params: Dict[str, Any],
                 model_dim: Dict[str, Tuple[int, ...]], k_value: int = None):
        self.server_id = server_id
        self.private_key = private_key
        self.public_keys = public_keys
        self.noise_diffs = noise_diffs
        self.k_value = k_value  # 服务器1保存k1，服务器2保存k2
        self.hash_func = hashlib.sha256  # 使用SHA256作为哈希函数

        self.hash_funcs = {
            layer: LinearHomomorphicHash(
                hash_params['prime'],
                hash_params['generator'],
                int(np.prod(shape))
            ) for layer, shape in model_dim.items()
        }

        self.client_gradients = {}
        self.online_clients = set()
        self.aggregated_result = None
        self.crypto_utils = CryptoUtils()

    def _verify_signature(self, public_key, message: bytes, signature: bytes) -> bool:
        """内部签名验证方法"""
        try:
            return self.crypto_utils.verify_signature(public_key, message, signature)
        except Exception as e:
            print(f"签名验证错误: {str(e)}")
            return False

    def receive_client_data(self, client_id: int, gradients: Dict[str, torch.Tensor]) -> bool:
        """
        接收并存储客户端上传的梯度数据

        参数:
            client_id: 客户端ID
            gradients: 客户端上传的梯度数据 {layer: tensor}

        返回:
            bool: 是否成功接收数据
        """
        # 检查梯度层结构是否一致
        if self.client_gradients and set(gradients.keys()) != set(
                self.client_gradients[next(iter(self.client_gradients))].keys()):
            raise ValueError("客户端上传的梯度层不匹配")

        self.client_gradients[client_id] = gradients
        self.online_clients.add(client_id)
        return True

    def get_online_clients(self) -> Set[int]:
        """获取当前在线客户端集合的副本"""
        return self.online_clients.copy()

    def compute_compensation_noise(self, selected_clients: Set[int], dropped_clients: Set[int]):
        """简化版本，不再计算补偿噪声"""
        return {}

    def aggregate_params(self, client_ids: List[int]) -> Dict[str, torch.Tensor]:
        if not client_ids:
            raise ValueError("客户端列表不能为空")

        aggregated = {}
        first_client = client_ids[0]
        if first_client not in self.client_gradients:
            raise ValueError(f"客户端 {first_client} 数据不存在")

        for layer in self.client_gradients[first_client]:
            param_sum = torch.zeros_like(self.client_gradients[first_client][layer])
            for cid in client_ids:
                if cid not in self.client_gradients:
                    raise ValueError(f"客户端 {cid} 数据不存在")
                param_sum += self.client_gradients[cid][layer]
            aggregated[layer] = param_sum
        return aggregated

    def prepare_aggregation_proof(self, client_ids: List[int], broadcast_data: Dict[int, Dict]) -> Tuple[
        Dict[str, int], Dict[str, bytes]]:
        is_server1 = (self.server_id == len(self.public_keys) - 2)

        aggregated = self.aggregate_params(client_ids)

        agg_hashes = {
            layer: self.hash_funcs[layer](param)
            for layer, param in aggregated.items()
        }

        agg_signatures = {
            layer: self.crypto_utils.sign_data(
                self.private_key,
                f"{self.server_id}:{layer}:{h}".encode()
            )
            for layer, h in agg_hashes.items()
        }

        self.aggregated_result = {
            'params': aggregated,
            'online_clients': len(client_ids)
        }

        return agg_hashes, agg_signatures

    def verify_aggregation(self, client_ids: List[int], broadcast_data: Dict[int, Dict],
                           peer_hashes: Dict[str, int], peer_signatures: Dict[str, bytes]) -> bool:
        loguru.logger.info(f"[Server {self.server_id}] 开始完整性验证...")
        is_server1 = (self.server_id == len(self.public_keys) - 2)

        # ===== 第一步：验证客户端签名 =====
        loguru.logger.info("验证在线客户端的签名...")
        valid_client_ids = []  # 实际通过验证的客户端
        for cid in client_ids:
            client_data = broadcast_data.get(cid, {})
            if not client_data:
                loguru.logger.info(f"客户端 {cid} 无广播数据")
                continue  # 跳过无效客户端但继续验证其他客户端

            layer_verified = True
            for layer in peer_hashes:
                try:
                    sig_field = 'sig1' if is_server1 else 'sig2'
                    hash_field = 'h1' if is_server1 else 'h2'
                    sig_data = f"{cid}:{layer}:{client_data['layers'][layer][hash_field]}".encode()

                    if not self._verify_signature(
                            self.public_keys[cid],
                            sig_data,
                            client_data['layers'][layer][sig_field]
                    ):
                        loguru.logger.info(f"客户端 {cid} 层 {layer} 签名验证失败")
                        layer_verified = False
                        break
                except Exception as e:
                    loguru.logger.info(f"客户端 {cid} 签名验证异常: {str(e)}")
                    layer_verified = False
                    break

            if layer_verified:
                valid_client_ids.append(cid)

        if not valid_client_ids:
            loguru.logger.info("⚠️ 无有效客户端数据通过验证")
            return False

        # ===== 第二步：验证对等服务器签名 =====
        loguru.logger.info("验证对等服务器的签名...")
        peer_id = len(self.public_keys) - 2 if not is_server1 else len(self.public_keys) - 1
        for layer in peer_hashes:
            sig_data = f"{peer_id}:{layer}:{peer_hashes[layer]}".encode()
            if not self._verify_signature(self.public_keys[peer_id], sig_data, peer_signatures[layer]):
                loguru.logger.info(f"对等服务器 {peer_id} 层 {layer} 签名验证失败")
                return False

        # ===== 第三步：哈希一致性验证 =====
        loguru.logger.info("验证对等服务器聚合梯度完整性...")
        for layer in peer_hashes:
            hash_field = 'h2' if is_server1 else 'h1'
            prime = self.hash_funcs[layer].prime  # 使用 gmpy2 的 mpz 类型

            # 使用乘法同态：H(x+y) = H(x) * H(y) mod p
            product_hash = 1  # 乘法单位元
            for cid in valid_client_ids:
                client_hash = broadcast_data[cid]['layers'][layer][hash_field]
                product_hash = (product_hash * client_hash) % prime

            server_hash = peer_hashes[layer]
            
            # 验证聚合哈希值是否一致
            if product_hash != server_hash:
                loguru.logger.info(f"层 {layer} 哈希验证失败 (product:{product_hash} vs server:{server_hash})")
                return False

        loguru.logger.info("所有验证通过!")
        return True

    def compute_dropped_client_info(self, dropped_clients: Set[int]) -> Dict[int, int]:
        """计算掉线客户端的u_j部分值"""
        dropped_info = {}
        for client_id in dropped_clients:
            pk_bytes = str(self.public_keys[client_id]).encode()
            h = self.hash_func()
            h.update(str(self.k_value).encode() + pk_bytes)
            u_part = int(h.hexdigest(), 16)
            dropped_info[client_id] = u_part
        return dropped_info

    def finalize_aggregation(self,
                             compensation_noise: Dict[str, torch.Tensor],
                             peer_signatures: Dict[str, bytes],
                             verification_passed: bool = True,
                             dropped_clients: Set[int] = None) -> Dict:
        if not self.aggregated_result:
            raise RuntimeError("无可用聚合结果")

        if not verification_passed:
            return {'verification_passed': False}

        # 计算掉线客户端的u_j部分值
        dropped_info = {}
        if dropped_clients:
            dropped_info = self.compute_dropped_client_info(dropped_clients)

        return {
            'params': self.aggregated_result['params'],
            'compensation_noise': compensation_noise,
            'online_clients': self.aggregated_result['online_clients'],
            'signatures': peer_signatures,
            'verification_passed': True,
            'dropped_clients_info': dropped_info  # 添加掉线客户端信息
        }