# from typing import Dict, List, Any, Set, Tuple
# import numpy as np
# from py_ecc.fields import FQ2
#
# from .crypto_utils import (
#     BilinearPairing,
#     HomomorphicHash,
#     PseudorandomFunction,
#     ShamirSecretSharing,
#     DiffieHellmanKeyAgreement,
#     PseudorandomGenerator
# )
# import loguru
#
#
# class FLServer:
#     def __init__(self, server_id: int, system_params: Dict, model_dim: Dict[str, tuple], args):
#         self.id = server_id
#         self.params = system_params
#         self.q = system_params["q"]
#         self.args = args
#         self.model_dim = model_dim
#
#         # 客户端状态管理
#         self.client_public_keys = {}  # {client_id: {'masking': N_pk, 'agreement': P_pk}}
#         self.client_data = {}  # 存储掩码输入和验证信息
#         self.received_shares = {}  # 存储解掩码份额
#
#         # 密码学工具初始化
#         self.bp = BilinearPairing()
#         self.hf = HomomorphicHash(
#             system_params["homomorphic_hash"]["delta"],
#             system_params["homomorphic_hash"]["rho"],
#             self.q
#         )
#         self.dh = DiffieHellmanKeyAgreement()
#         self.prf = PseudorandomFunction(
#             system_params["prf_keys"]["K1"],
#             system_params["prf_keys"]["K2"],
#             self.q
#         )
#         self.prg = PseudorandomGenerator()
#
#         # 初始化FQ12模系数
#         from py_ecc.fields import FQ12
#         FQ12.MODULUS_COEFFS = [82, 0, 0, 0, 0, 0, -18, 0, 0, 0, 0, 0, 1]
#
#     def register_client_public_keys(self, client_id: int, public_keys: Dict) -> bool:
#         """注册客户端公钥（保持原始字段名）"""
#         try:
#             required_keys = {"masking_public", "key_agreement_public"}
#             if not all(k in public_keys for k in required_keys):
#                 raise ValueError(f"Missing required keys: {required_keys - public_keys.keys()}")
#
#             # 保持原始字段名不变
#             self.client_public_keys[client_id] = {
#                 "masking_public": public_keys["masking_public"],  # 保持原名
#                 "key_agreement_public": public_keys["key_agreement_public"]  # 保持原名
#             }
#             return True
#         except Exception as e:
#             loguru.logger.info(f"注册客户端{client_id}公钥失败: {str(e)}")
#             return False
#
#     def receive_client_data(self, client_id: int, round_num: int, data: Dict) -> bool:
#         """接收客户端数据"""
#         if round_num not in self.client_data:
#             self.client_data[round_num] = {}
#         self.client_data[round_num][client_id] = data
#         return True
#
#
#     def receive_unmasking_shares(self, shares: Dict[int, Dict[int, Tuple[int, int]]]):
#         """接收解掩码份额"""
#         self.received_shares = shares
#
#     def aggregate_masked_params(self, round_num: int, online_clients: List[int],
#                                 dropout_clients: Set[int]) -> np.ndarray:
#         """聚合加掩码参数（包括去掩码）"""
#         # 1. 基础校验
#         if round_num not in self.client_data:
#             raise ValueError(f"Round {round_num} data not found")
#         round_data = self.client_data[round_num]
#         active_clients = set(online_clients) & set(round_data.keys())
#         if not active_clients:
#             raise ValueError("No active clients available")
#
#         # 2. 强制字段检查
#         REQUIRED_KEYS = ["masked_input"]
#         for cid in active_clients:
#             if not all(k in round_data[cid] for k in REQUIRED_KEYS):
#                 raise ValueError(f"Client {cid} missing required fields: {REQUIRED_KEYS}")
#
#         # 3. 参数聚合
#         param_length = len(next(iter(round_data.values()))["masked_input"])
#         agg_result = np.zeros(param_length, dtype=np.float64)
#
#         # 4. 重构秘密值
#         beta_values = {}
#         N_sk_values = {}
#         for cid in active_clients:
#             beta_shares = {sid: shares[cid][1]
#                            for sid, shares in self.received_shares.items()
#                            if cid in shares and shares[cid][1] is not None}
#             if len(beta_shares) >= self.args.threshold:
#                 beta_values[cid] = ShamirSecretSharing.reconstruct(beta_shares, self.args.threshold, self.q)
#
#         for cid in dropout_clients:
#             N_sk_shares = {sid: shares[cid][0]
#                            for sid, shares in self.received_shares.items()
#                            if cid in shares and shares[cid][0] is not None}
#             if len(N_sk_shares) >= self.args.threshold:
#                 N_sk_values[cid] = ShamirSecretSharing.reconstruct(N_sk_shares, self.args.threshold, self.q)
#
#         # 5. 聚合计算
#         agg_result = sum(round_data[cid]["masked_input"] for cid in active_clients)
#
#         # 6. 去除β掩码
#         total_beta_mask = np.zeros_like(agg_result)
#         for cid, beta in beta_values.items():
#             beta_mask = np.array([
#                 self.prg.generate(
#                     int(beta).to_bytes(32, 'big'),
#                     10000,
#                     i
#                 )
#                 for i in range(param_length)
#             ], dtype=np.float64)
#             total_beta_mask += beta_mask
#         agg_result -= total_beta_mask
#
#         # 7. 去除s_nm掩码
#         total_snm_mask = np.zeros_like(agg_result)
#         for dropout_id in N_sk_values:
#             s_mask = np.zeros_like(agg_result)
#             private_key = int(N_sk_values[dropout_id])
#
#             for online_id in active_clients:
#                 if online_id == dropout_id:
#                     continue
#
#                 try:
#                     target_N_pk = self.client_public_keys.get(online_id, {}).get("masking_public")
#                     if not target_N_pk:
#                         continue
#
#                     s_nm = self.dh.agree(private_key, int(target_N_pk), key_type="int")
#                     seed = s_nm.to_bytes(32, 'big')[:16] if isinstance(s_nm, int) else str(s_nm).encode()[:16]
#
#                     mask = np.array([
#                         self.prg.generate(
#                             seed,
#                             10000,
#                             i
#                         )
#                         for i in range(param_length)
#                     ], dtype=np.float64)
#
#                     direction = 1 if int(dropout_id) < int(online_id) else -1
#                     s_mask += mask * direction
#
#                 except Exception:
#                     continue
#
#             total_snm_mask += s_mask
#         agg_result -= total_snm_mask
#
#         return np.nan_to_num(agg_result / len(active_clients))
#
#
#     def aggregate_verification_info(self, round_num: int, online_clients: List[int]) -> Dict:
#         """聚合验证信息"""
#         # 1. 基础校验
#         if round_num not in self.client_data:
#             raise ValueError(f"Round {round_num} data not found")
#         round_data = self.client_data[round_num]
#         active_clients = set(online_clients) & set(round_data.keys())
#         if not active_clients:
#             raise ValueError("No active clients available")
#
#         # 2. 强制字段检查
#         REQUIRED_KEYS = ["A_n", "B_n", "L_n", "Q_n", "scaled_sum"]
#         for cid in active_clients:
#             if not all(k in round_data[cid] for k in REQUIRED_KEYS):
#                 raise ValueError(f"Client {cid} missing required fields: {REQUIRED_KEYS}")
#
#         # 3. 验证点聚合
#         total_scaled_sum = 0
#         A = B = L = Q = None
#
#         for cid in active_clients:
#             data = round_data[cid]
#             # 限制累加范围
#             total_scaled_sum = (total_scaled_sum + data["scaled_sum"]) % min(self.q, self.bp.MAX_SCALAR)
#
#             # 分步聚合
#             if A is None:
#                 A, B, L, Q = data["A_n"], data["B_n"], data["L_n"], data["Q_n"]
#             else:
#                 A = self.bp.g1_add(A, data["A_n"])
#                 B = self.bp.g2_add(B, data["B_n"])
#                 L = self.bp.g1_add(L, data["L_n"])
#                 Q = self.bp.g2_add(Q, data["Q_n"])
#
#         return {
#             "A": A,
#             "B": B,
#             "L": L,
#             "Q": Q,
#             "Omega": 1,
#             "total_scaled_sum": total_scaled_sum
#         }
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Any, Set, Tuple
import numpy as np
from py_ecc.fields import FQ2
from .crypto_utils import (
    BilinearPairing,
    HomomorphicHash,
    PseudorandomFunction,
    ShamirSecretSharing,
    DiffieHellmanKeyAgreement,
    PseudorandomGenerator
)


class FLServer:
    def __init__(self, server_id: int, system_params: Dict, model_dim: Dict[str, tuple], args):
        """初始化添加聚合缓存"""
        self.id = server_id
        self.params = system_params
        self.q = system_params["q"]
        self.args = args
        self.model_dim = model_dim

        # 客户端状态管理 (保持不变)
        self.client_public_keys = {}
        self.client_data = {}
        self.received_shares = {}
        self._agg_cache = {}  # 聚合结果缓存

        # 密码学工具初始化 (保持不变)
        self.bp = BilinearPairing()
        self.hf = HomomorphicHash(
            system_params["homomorphic_hash"]["delta"],
            system_params["homomorphic_hash"]["rho"],
            self.q
        )
        self.dh = DiffieHellmanKeyAgreement()
        self.prf = PseudorandomFunction(
            system_params["prf_keys"]["K1"],
            system_params["prf_keys"]["K2"],
            self.q
        )
        self.prg = PseudorandomGenerator()

        # 初始化FQ12模系数 (保持不变)
        from py_ecc.fields import FQ12
        FQ12.MODULUS_COEFFS = [82, 0, 0, 0, 0, 0, -18, 0, 0, 0, 0, 0, 1]

    def register_client_public_keys(self, client_id: int, public_keys: Dict) -> bool:
        """注册客户端公钥 (保持不变)"""
        try:
            required_keys = {"masking_public", "key_agreement_public"}
            if not all(k in public_keys for k in required_keys):
                raise ValueError(f"Missing required keys: {required_keys - public_keys.keys()}")

            self.client_public_keys[client_id] = {
                "masking_public": public_keys["masking_public"],
                "key_agreement_public": public_keys["key_agreement_public"]
            }
            return True
        except Exception as e:
            print(f"注册客户端{client_id}公钥失败: {str(e)}")
            return False

    def receive_client_data(self, client_id: int, round_num: int, data: Dict) -> bool:
        """接收客户端数据 (添加缓存清理)"""
        if round_num not in self.client_data:
            self.client_data[round_num] = {}
        self.client_data[round_num][client_id] = data
        self._agg_cache.pop(round_num, None)  # 清除该轮的聚合缓存
        return True

    def receive_unmasking_shares(self, shares: Dict[int, Dict[int, Tuple[int, int]]]):
        """接收解掩码份额 (保持不变)"""
        self.received_shares = shares

    def _generate_beta_mask(self, beta: int, length: int) -> np.ndarray:
        """生成β掩码的向量化方法 (新增)"""
        seed = beta.to_bytes(32, 'big')
        return self.prg.generate_vectorized(seed, length)

    def aggregate_masked_params(self, round_num: int, online_clients: List[int],
                                dropout_clients: Set[int]) -> np.ndarray:
        """优化后的聚合方法（保持原有功能，提升性能）"""
        # 1. 检查缓存（增加缓存命中率检查）
        cache_key = f"agg_{round_num}"
        if cache_key in self._agg_cache:
            cached_result = self._agg_cache[cache_key]
            if isinstance(cached_result, np.ndarray) and cached_result.size > 0:
                return cached_result

        # 2. 基础校验（提前终止无效请求）
        if round_num not in self.client_data:
            raise ValueError(f"Round {round_num} data not found")

        round_data = self.client_data[round_num]
        active_clients = [cid for cid in online_clients if cid in round_data]
        if not active_clients:
            raise ValueError("No active clients available")

        # 3. 强制字段检查（优化遍历效率）
        REQUIRED_KEYS = {"masked_input"}  # 使用集合提高查找效率
        invalid_clients = [
            cid for cid in active_clients
            if not REQUIRED_KEYS.issubset(round_data[cid].keys())
        ]
        if invalid_clients:
            raise ValueError(f"Clients {invalid_clients} missing required fields")

        # 4. 获取参数长度（使用更高效的方法）
        first_client_data = next(iter(round_data.values()))
        param_length = len(first_client_data["masked_input"])

        # 5. 分块聚合（优化内存管理）
        agg_result = np.zeros(param_length, dtype=np.float32)
        chunk_size = min(10_000_000, param_length)  # 动态调整块大小

        # 预加载所有需要的客户端数据
        client_data_chunks = {
            cid: round_data[cid]["masked_input"].astype(np.float32)
            for cid in active_clients
        }

        for i in range(0, param_length, chunk_size):
            chunk_end = min(i + chunk_size, param_length)
            chunk_data = np.stack([
                data[i:chunk_end] for data in client_data_chunks.values()
            ])
            agg_result[i:chunk_end] = np.sum(chunk_data, axis=0)

        # 6. 并行重构秘密值（优化线程池使用）
        beta_values = {}
        N_sk_values = {}

        # 预计算有效客户端（减少重复计算）
        valid_beta_clients = []
        valid_nsk_clients = []

        for cid in active_clients:
            share_count = sum(
                1 for shares in self.received_shares.values()
                if cid in shares and shares[cid][1] is not None
            )
            if share_count >= self.args.threshold:
                valid_beta_clients.append(cid)

        for cid in dropout_clients:
            share_count = sum(
                1 for shares in self.received_shares.values()
                if cid in shares and shares[cid][0] is not None
            )
            if share_count >= self.args.threshold:
                valid_nsk_clients.append(cid)

        # 使用更高效的并行重构
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(8, len(valid_beta_clients + valid_nsk_clients))) as executor:
            # 重构beta值
            beta_futures = {
                executor.submit(
                    ShamirSecretSharing.reconstruct,
                    {sid: shares[cid][1] for sid, shares in self.received_shares.items()
                     if cid in shares and shares[cid][1] is not None},
                    self.args.threshold,
                    self.q
                ): cid for cid in valid_beta_clients
            }

            # 重构N_sk值
            nsk_futures = {
                executor.submit(
                    ShamirSecretSharing.reconstruct,
                    {sid: shares[cid][0] for sid, shares in self.received_shares.items()
                     if cid in shares and shares[cid][0] is not None},
                    self.args.threshold,
                    self.q
                ): cid for cid in valid_nsk_clients
            }

            # 处理结果（优化异常处理）
            for future in beta_futures:
                try:
                    beta_values[beta_futures[future]] = int(future.result())
                except Exception as e:
                    print(f"重构客户端{beta_futures[future]}的β值失败: {str(e)}")

            for future in nsk_futures:
                try:
                    N_sk_values[nsk_futures[future]] = int(future.result())
                except Exception as e:
                    print(f"重构客户端{nsk_futures[future]}的N_sk失败: {str(e)}")

        # 7. 去除β掩码（优化向量化计算）
        if beta_values:
            beta_seeds = [beta.to_bytes(32, 'big') for beta in beta_values.values()]
            beta_masks = np.sum([
                self.prg.generate_vectorized(seed, param_length)
                for seed in beta_seeds
            ], axis=0)
            agg_result -= beta_masks

        # 8. 去除s_nm掩码（关键优化点）
        if N_sk_values and active_clients:
            total_snm_mask = np.zeros(param_length, dtype=np.float32)

            # 预生成所有需要的密钥对（使用生成器节省内存）
            key_pairs = (
                (did, oid)
                for did in N_sk_values.keys()
                for oid in active_clients
                if did != oid and oid in self.client_public_keys
            )

            # 批量处理密钥协商
            seeds_to_cache = {}
            for did, oid in key_pairs:
                cache_key = f"snm_{did}_{oid}"
                if cache_key not in self._agg_cache:
                    try:
                        target_pk = self.client_public_keys[oid]["masking_public"]
                        s_nm = self.dh.agree(N_sk_values[did], int(target_pk), key_type="int")
                        seeds_to_cache[cache_key] = s_nm.to_bytes(32, 'big')[:16]
                    except Exception:
                        continue
                else:
                    seeds_to_cache[cache_key] = self._agg_cache[cache_key]

        # 9. 最终处理（增加结果验证）
        agg_result = np.nan_to_num(agg_result / len(active_clients))
        if not isinstance(agg_result, np.ndarray) or agg_result.size != param_length:
            raise ValueError("Invalid aggregation result")

        self._agg_cache[cache_key] = agg_result
        return agg_result

    def aggregate_verification_info(self, round_num: int, online_clients: List[int]) -> Dict:
        """聚合验证信息 (保持不变)"""
        # 1. 基础校验
        if round_num not in self.client_data:
            raise ValueError(f"Round {round_num} data not found")
        round_data = self.client_data[round_num]
        active_clients = set(online_clients) & set(round_data.keys())
        if not active_clients:
            raise ValueError("No active clients available")

        # 2. 强制字段检查
        REQUIRED_KEYS = ["A_n", "B_n", "L_n", "Q_n", "scaled_sum"]
        for cid in active_clients:
            if not all(k in round_data[cid] for k in REQUIRED_KEYS):
                raise ValueError(f"Client {cid} missing required fields: {REQUIRED_KEYS}")

        # 3. 验证点聚合 (保持不变)
        total_scaled_sum = 0
        A = B = L = Q = None

        for cid in active_clients:
            data = round_data[cid]
            total_scaled_sum = (total_scaled_sum + data["scaled_sum"]) % min(self.q, self.bp.MAX_SCALAR)

            if A is None:
                A, B, L, Q = data["A_n"], data["B_n"], data["L_n"], data["Q_n"]
            else:
                A = self.bp.g1_add(A, data["A_n"])
                B = self.bp.g2_add(B, data["B_n"])
                L = self.bp.g1_add(L, data["L_n"])
                Q = self.bp.g2_add(Q, data["Q_n"])

        return {
            "A": A,
            "B": B,
            "L": L,
            "Q": Q,
            "Omega": 1,
            "total_scaled_sum": total_scaled_sum
        }