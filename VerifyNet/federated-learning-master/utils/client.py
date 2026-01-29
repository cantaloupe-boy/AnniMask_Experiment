# import os
# from _pydecimal import Decimal
#
# import torch
# import numpy as np
# from torch import nn
# from torch.utils.data import Dataset, DataLoader
# from typing import Dict, List, Tuple, Any, Set
# from Crypto.Cipher import AES
# from Crypto.Util.Padding import pad, unpad
# from .crypto_utils import (
#     BilinearPairing,
#     HomomorphicHash,
#     PseudorandomFunction,
#     ShamirSecretSharing,
#     DiffieHellmanKeyAgreement,
#     PseudorandomGenerator
# )
# from py_ecc.fields import FQ12, FQ2
#
#
# class DatasetSplit(Dataset):
#     """客户端本地数据集分割"""
#
#     def __init__(self, dataset, idxs):
#         self.dataset = dataset
#         self.idxs = list(idxs)
#
#     def __len__(self):
#         return len(self.idxs)
#
#     def __getitem__(self, item):
#         return self.dataset[self.idxs[item]]
#
#
# class FLClient:
#     def __init__(self, client_id: int, key_material: Dict, system_params: Dict, args):
#         """
#         完全符合协议规范的客户端实现
#         参数:
#             client_id: 客户端唯一标识
#             key_material: {
#                 "masking": {"public": N_pk, "private": N_sk},
#                 "key_agreement": {"public": P_pk, "private": P_sk}
#             }
#             system_params: 系统公共参数
#             args: 训练参数
#         """
#         self.id = client_id
#         self.args = args
#         self.loss_func = nn.CrossEntropyLoss()
#
#         # 初始化密钥材料（严格区分两种密钥体系）
#         self.N_pk = int(key_material["masking"]["public"])  # 掩码公钥
#         self.N_sk = int(key_material["masking"]["private"])  # 掩码私钥
#         self.P_pk = key_material["key_agreement"]["public"]  # 身份公钥
#         self.P_sk = key_material["key_agreement"]["private"]  # 身份私钥
#
#         # 系统参数
#         self.q = system_params["q"]
#         self.bp = BilinearPairing()
#         self.dh = DiffieHellmanKeyAgreement()
#         self.prg = PseudorandomGenerator()
#         self.hf = HomomorphicHash(
#             system_params["homomorphic_hash"]["delta"],
#             system_params["homomorphic_hash"]["rho"],
#             self.q
#         )
#         self.prf = PseudorandomFunction(
#             system_params["prf_keys"]["K1"],
#             system_params["prf_keys"]["K2"],
#             self.q
#         )
#
#         # 训练状态
#         self.ldr_train = None
#         self.local_model = None
#
#         # 协议执行状态
#         self.beta_n = None
#         self.other_public_keys = {}  # 存储其他客户端的公钥 {id: {"P_pk": ..., "N_pk": ...}}
#         self.received_shares = {}  # 存储接收到的加密份额
#
#         # 初始化FQ12模系数（关键安全设置）
#         if not hasattr(FQ12, 'MODULUS_COEFFS'):
#             FQ12.MODULUS_COEFFS = [82, 0, 0, 0, 0, 0, -18, 0, 0, 0, 0, 0, 1]
#
#     def prepare_local_data(self, dataset, idxs):
#         """准备本地训练数据"""
#         self.ldr_train = DataLoader(
#             DatasetSplit(dataset, idxs),
#             batch_size=self.args.local_bs,
#             shuffle=True
#         )
#
#     def local_train(self, net):
#         """
#         本地训练过程
#         返回: 平均训练损失
#         """
#         net.train()
#         optimizer = torch.optim.SGD(
#             net.parameters(),
#             lr=self.args.lr,
#             momentum=self.args.momentum
#         )
#
#         epoch_loss = []
#         for _ in range(self.args.local_ep):
#             batch_loss = []
#             for batch_idx, (images, labels) in enumerate(self.ldr_train):
#                 images, labels = images.to(self.args.device), labels.to(self.args.device)
#                 optimizer.zero_grad()
#                 outputs = net(images)
#                 loss = self.loss_func(outputs, labels)
#                 loss.backward()
#                 optimizer.step()
#                 batch_loss.append(loss.item())
#             epoch_loss.append(sum(batch_loss) / len(batch_loss))
#
#         self.local_model = net
#         return sum(epoch_loss) / len(epoch_loss)
#
#     def round0_prepare_public_keys(self) -> Dict:
#         """注册两种公钥到服务器"""
#         return {
#             "client_id": self.id,
#             "masking_public": self.N_pk,  # 用于Round2掩码
#             "key_agreement_public": self.P_pk,  # 用于Round1加密
#             "verification": True
#         }
#
#     def round1_key_sharing(self, selected_clients: List[int]) -> Dict[int, bytes]:
#         """简化版密钥共享"""
#         encrypted_shares = {}
#
#         # 生成Shamir份额
#         self.beta_n = int.from_bytes(os.urandom(32), 'big') % self.q
#         beta_shares = ShamirSecretSharing.share(self.beta_n, self.args.threshold, len(selected_clients), self.q)
#         N_sk_shares = ShamirSecretSharing.share(int(self.N_sk), self.args.threshold, len(selected_clients), self.q)
#
#         for idx, target_id in enumerate(selected_clients):
#             if target_id == self.id:
#                 continue
#
#             # 获取目标客户端公钥
#             target_pubkey = self.other_public_keys[target_id]["key_agreement_public"]
#
#             # 直接协商密钥（不再捕获异常）
#             s_encrypt = self.dh.agree(
#                 private_key=int(self.P_sk),
#                 public_key=target_pubkey,
#                 key_type="ec" if isinstance(target_pubkey, tuple) else "int"
#             )
#
#             # 加密份额
#             plaintext = f"{self.id}||{target_id}||{N_sk_shares[idx + 1]}||{beta_shares[idx + 1]}"
#             iv = os.urandom(16)
#             cipher = AES.new(s_encrypt, AES.MODE_CBC, iv=iv)
#             encrypted_shares[target_id] = iv + cipher.encrypt(pad(plaintext.encode(), AES.block_size))
#
#         return encrypted_shares
#
#     def round2_mask_input(self, selected_clients: List[int]) -> Dict:
#         """Round2: 仅处理加掩码部分"""
#         # 1. 参数准备
#         params = []
#         for param in self.local_model.parameters():
#             param_data = param.data.cpu().numpy().flatten()
#             param_data = np.nan_to_num(param_data)
#             param_data = np.clip(param_data, -10.0, 10.0).astype(np.float64)
#             params.append(param_data)
#         x_n = np.concatenate(params)
#
#         # 2. 生成β掩码
#         beta_mask = np.array([
#             self.prg.generate(
#                 self.beta_n.to_bytes(32, 'big'),
#                 10000,
#                 i
#             )
#             for i in range(len(x_n))
#         ], dtype=np.float64)
#
#         # 3. 生成s_nm掩码
#         total_snm_mask = np.zeros_like(x_n)
#         for target_id in selected_clients:
#             if target_id == self.id:
#                 continue
#
#             target_N_pk = self.other_public_keys.get(target_id, {}).get("masking_public")
#             if not target_N_pk:
#                 continue
#
#             try:
#                 private_key = int(self.N_sk)
#                 public_key = int(target_N_pk)
#                 s_nm = self.dh.agree(private_key, public_key, key_type="int")
#
#                 if isinstance(s_nm, int):
#                     seed = s_nm.to_bytes(32, 'big')[:16]
#                 else:
#                     seed = s_nm[:16] if isinstance(s_nm, bytes) else str(s_nm).encode()[:16]
#
#                 mask = np.array([
#                     self.prg.generate(seed, 10000, i)
#                     for i in range(len(x_n))
#                 ], dtype=np.float64)
#
#                 direction = 1 if self.id < target_id else -1
#                 total_snm_mask += mask * direction
#
#             except Exception:
#                 continue
#
#         # 4. 构造掩码输入
#         x_hat = x_n + beta_mask + total_snm_mask
#
#         return {
#             "client_id": self.id,
#             "masked_input": x_hat,
#             "scaled_sum": abs(int(np.sum(x_n) * 100)) % min(self.q, self.bp.MAX_SCALAR)
#         }
#
#     def round2_generate_verification(self) -> Dict:
#         """生成验证信息"""
#         # 安全计算验证点
#         scaled_sum = abs(
#             int(np.sum([param.data.cpu().numpy().sum() for param in self.local_model.parameters()]) * 100)) % min(
#             self.q, self.bp.MAX_SCALAR)
#
#         # 分步计算避免大数
#         A, B = self.hf.hash(scaled_sum)
#         E, F = self.prf.evaluate(str(self.id), "sum")
#
#         # 安全计算L_n和Q_n
#         temp_g1 = self.bp.g1_add(E, self.bp.g1_mul(A, -1))
#         temp_g2 = self.bp.g2_add(F, self.bp.g2_mul(B, -1))
#
#         # 分解计算过程
#         inv_factor = pow(7, -1, min(self.q, self.bp.MAX_SCALAR))
#         L_n = self.bp.g1_mul(temp_g1, inv_factor)
#         Q_n = self.bp.g2_mul(temp_g2, inv_factor)
#
#         return {
#             "client_id": self.id,
#             "A_n": A,
#             "B_n": B,
#             "L_n": L_n,
#             "Q_n": Q_n,
#             "Omega_n": 1
#         }
#
#     def round3_unmasking(self, online_clients: List[int], received_shares: Dict[int, bytes]) -> Dict[
#         int, Tuple[int, int]]:
#         decrypted_shares = {}
#         online_set = set(online_clients)
#
#         for source_id, ciphertext in received_shares.items():
#             source_pubkey = self.other_public_keys.get(source_id, {}).get("key_agreement_public")
#             if not source_pubkey:
#                 continue
#
#             try:
#                 # 密钥协商（必须与round1_key_sharing完全一致）
#                 s_decrypt = self.dh.agree(
#                     private_key=int(self.P_sk),
#                     public_key=source_pubkey,
#                     key_type="ec" if isinstance(source_pubkey, tuple) else "int"
#                 )
#
#                 # 直接使用协商结果作为密钥（与加密端完全一致）
#                 aes_key = s_decrypt[:16] if isinstance(s_decrypt, bytes) else str(s_decrypt).encode()[:16]
#
#                 # AES解密
#                 iv = ciphertext[:16]
#                 cipher = AES.new(aes_key, AES.MODE_CBC, iv=iv)
#                 plaintext = unpad(cipher.decrypt(ciphertext[16:]), AES.block_size).decode()
#
#                 # 解析份额
#                 parts = plaintext.split("||")
#                 if len(parts) != 4:
#                     continue
#
#                 # 转换类型
#                 sender_id = int(parts[0])
#                 target_id = int(parts[1])
#                 N_sk_share = int(parts[2]) if parts[2] != 'None' else None
#                 beta_share = int(parts[3]) if parts[3] != 'None' else None
#
#                 if target_id != self.id:
#                     continue
#
#                 # 存储结果
#                 decrypted_shares[sender_id] = (
#                     (None, beta_share) if sender_id in online_set
#                     else (N_sk_share, None)
#                 )
#
#             except Exception:
#                 continue
#
#         return decrypted_shares
#
#     def round4_verification(self, aggregated_result: Dict) -> bool:
#         """修正后的验证逻辑"""
#         # 基础检查
#         REQUIRED_KEYS = ["sigma", "A", "B", "L", "Q", "Omega"]
#         if not all(k in aggregated_result for k in REQUIRED_KEYS):
#             return False
#
#         # 验证点有效性
#         if not (self.bp.validate_point(aggregated_result["A"]) and
#                 self.bp.validate_point(aggregated_result["B"], is_g1=False)):
#             return False
#
#         try:
#             # 核心配对验证
#             pair1 = self.bp.pair(aggregated_result["A"], self.bp.G2)
#             pair2 = self.bp.pair(self.bp.G1, aggregated_result["B"])
#
#             # 修正验证逻辑：当配对结果相等时返回True
#             return (self.bp.fq12_eq(pair1, pair2) and
#                     aggregated_result["Omega"] == 1)
#         except Exception:
#             return False
#

import os
from _pydecimal import Decimal
import torch
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Any, Set
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad
from .crypto_utils import (
    BilinearPairing,
    HomomorphicHash,
    PseudorandomFunction,
    ShamirSecretSharing,
    DiffieHellmanKeyAgreement,
    PseudorandomGenerator
)
from py_ecc.fields import FQ12, FQ2


class DatasetSplit(Dataset):
    """客户端本地数据集分割 (保持不变)"""
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        return self.dataset[self.idxs[item]]


class FLClient:
    def __init__(self, client_id: int, key_material: Dict, system_params: Dict, args):
        """初始化添加缓存机制"""
        self.id = client_id
        self.args = args
        self.loss_func = nn.CrossEntropyLoss()

        # 密钥材料 (保持不变)
        self.N_pk = int(key_material["masking"]["public"])
        self.N_sk = int(key_material["masking"]["private"])
        self.P_pk = key_material["key_agreement"]["public"]
        self.P_sk = key_material["key_agreement"]["private"]

        # 系统参数 (保持不变)
        self.q = system_params["q"]
        self.bp = BilinearPairing()
        self.dh = DiffieHellmanKeyAgreement()
        self.prg = PseudorandomGenerator()
        self.hf = HomomorphicHash(
            system_params["homomorphic_hash"]["delta"],
            system_params["homomorphic_hash"]["rho"],
            self.q
        )
        self.prf = PseudorandomFunction(
            system_params["prf_keys"]["K1"],
            system_params["prf_keys"]["K2"],
            self.q
        )

        # 训练状态 (保持不变)
        self.ldr_train = None
        self.local_model = None

        # 协议执行状态 (添加缓存)
        self.beta_n = None
        self.other_public_keys = {}
        self.received_shares = {}
        self._param_cache = None  # 模型参数缓存
        self._key_cache = {}      # 密钥协商缓存

        # 初始化FQ12模系数 (保持不变)
        if not hasattr(FQ12, 'MODULUS_COEFFS'):
            FQ12.MODULUS_COEFFS = [82, 0, 0, 0, 0, 0, -18, 0, 0, 0, 0, 0, 1]

    def prepare_local_data(self, dataset, idxs):
        """准备本地训练数据 (保持不变)"""
        self.ldr_train = DataLoader(
            DatasetSplit(dataset, idxs),
            batch_size=self.args.local_bs,
            shuffle=True
        )

    def local_train(self, net):
        """本地训练过程 (保持不变)"""
        net.train()
        optimizer = torch.optim.SGD(
            net.parameters(),
            lr=self.args.lr,
            momentum=self.args.momentum
        )

        epoch_loss = []
        for _ in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                optimizer.zero_grad()
                outputs = net(images)
                loss = self.loss_func(outputs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))

        self.local_model = net
        self._param_cache = None  # 清空参数缓存
        return sum(epoch_loss) / len(epoch_loss)

    def round0_prepare_public_keys(self) -> Dict:
        """注册公钥到服务器 (保持不变)"""
        return {
            "client_id": self.id,
            "masking_public": self.N_pk,
            "key_agreement_public": self.P_pk,
            "verification": True
        }

    def round1_key_sharing(self, selected_clients: List[int]) -> Dict[int, bytes]:
        """密钥共享阶段 (添加密钥缓存)"""
        encrypted_shares = {}

        # 生成Shamir份额 (保持不变)
        self.beta_n = int.from_bytes(os.urandom(32), 'big') % self.q
        beta_shares = ShamirSecretSharing.share(self.beta_n, self.args.threshold, len(selected_clients), self.q)
        N_sk_shares = ShamirSecretSharing.share(int(self.N_sk), self.args.threshold, len(selected_clients), self.q)

        for idx, target_id in enumerate(selected_clients):
            if target_id == self.id:
                continue

            # 使用缓存密钥避免重复计算
            cache_key = f"key_{target_id}"
            if cache_key not in self._key_cache:
                target_pubkey = self.other_public_keys[target_id]["key_agreement_public"]
                s_encrypt = self.dh.agree(
                    private_key=int(self.P_sk),
                    public_key=target_pubkey,
                    key_type="ec" if isinstance(target_pubkey, tuple) else "int"
                )
                self._key_cache[cache_key] = s_encrypt

            # 加密份额
            plaintext = f"{self.id}||{target_id}||{N_sk_shares[idx + 1]}||{beta_shares[idx + 1]}"
            iv = os.urandom(16)
            cipher = AES.new(self._key_cache[cache_key], AES.MODE_CBC, iv=iv)
            encrypted_shares[target_id] = iv + cipher.encrypt(pad(plaintext.encode(), AES.block_size))

        return encrypted_shares

    def _get_model_params(self) -> np.ndarray:
        """获取模型参数的优化方法 (新增)"""
        if self._param_cache is None:
            params = []
            for param in self.local_model.parameters():
                param_data = param.data.cpu().numpy().flatten()
                param_data = np.nan_to_num(param_data)
                param_data = np.clip(param_data, -10.0, 10.0).astype(np.float32)  # 使用float32提高效率
                params.append(param_data)
            self._param_cache = np.concatenate(params)
        return self._param_cache

    def round2_mask_input(self, selected_clients: List[int]) -> Dict:
        """Round2掩码输入 (向量化优化)"""
        # 1. 获取模型参数 (使用缓存)
        x_n = self._get_model_params()
        param_length = len(x_n)

        # 2. 向量化生成β掩码
        seed = self.beta_n.to_bytes(32, 'big')
        beta_mask = self.prg.generate_vectorized(seed, param_length)

        # 3. 预计算所有s_nm掩码
        total_snm_mask = np.zeros(param_length, dtype=np.float32)
        for target_id in selected_clients:
            if target_id == self.id:
                continue

            target_N_pk = self.other_public_keys.get(target_id, {}).get("masking_public")
            if not target_N_pk:
                continue

            try:
                # 使用缓存密钥
                cache_key = f"snm_{target_id}"
                if cache_key not in self._key_cache:
                    s_nm = self.dh.agree(
                        private_key=int(self.N_sk),
                        public_key=int(target_N_pk),
                        key_type="int"
                    )
                    self._key_cache[cache_key] = s_nm.to_bytes(32, 'big')[:16]

                mask = self.prg.generate_vectorized(self._key_cache[cache_key], param_length)
                direction = 1 if self.id < target_id else -1
                total_snm_mask += mask * direction
            except Exception:
                continue

        # 4. 向量化操作
        x_hat = x_n + beta_mask + total_snm_mask

        return {
            "client_id": self.id,
            "masked_input": x_hat.astype(np.float16),  # 使用float16减少传输量
            "scaled_sum": abs(int(np.sum(x_n) * 100)) % min(self.q, self.bp.MAX_SCALAR)
        }

    def round2_generate_verification(self) -> Dict:
        """生成验证信息"""
        # 安全计算验证点
        scaled_sum = abs(
            int(np.sum([param.data.cpu().numpy().sum() for param in self.local_model.parameters()]) * 100)) % min(
            self.q, self.bp.MAX_SCALAR)

        # 分步计算避免大数
        A, B = self.hf.hash(scaled_sum)
        E, F = self.prf.evaluate(str(self.id), "sum")

        # 安全计算L_n和Q_n
        temp_g1 = self.bp.g1_add(E, self.bp.g1_mul(A, -1))
        temp_g2 = self.bp.g2_add(F, self.bp.g2_mul(B, -1))

        # 分解计算过程
        inv_factor = pow(7, -1, min(self.q, self.bp.MAX_SCALAR))
        L_n = self.bp.g1_mul(temp_g1, inv_factor)
        Q_n = self.bp.g2_mul(temp_g2, inv_factor)

        return {
            "client_id": self.id,
            "A_n": A,
            "B_n": B,
            "L_n": L_n,
            "Q_n": Q_n,
            "Omega_n": 1
        }

    def round3_unmasking(self, online_clients: List[int], received_shares: Dict[int, bytes]) -> Dict[int, Tuple[int, int]]:
        """解掩码阶段 (添加密钥缓存)"""
        decrypted_shares = {}
        online_set = set(online_clients)

        for source_id, ciphertext in received_shares.items():
            source_pubkey = self.other_public_keys.get(source_id, {}).get("key_agreement_public")
            if not source_pubkey:
                continue

            try:
                # 使用缓存密钥
                cache_key = f"key_{source_id}"
                if cache_key not in self._key_cache:
                    s_decrypt = self.dh.agree(
                        private_key=int(self.P_sk),
                        public_key=source_pubkey,
                        key_type="ec" if isinstance(source_pubkey, tuple) else "int"
                    )
                    self._key_cache[cache_key] = s_decrypt[:16] if isinstance(s_decrypt, bytes) else str(s_decrypt).encode()[:16]

                # AES解密
                iv = ciphertext[:16]
                cipher = AES.new(self._key_cache[cache_key], AES.MODE_CBC, iv=iv)
                plaintext = unpad(cipher.decrypt(ciphertext[16:]), AES.block_size).decode()

                # 解析份额 (保持不变)
                parts = plaintext.split("||")
                if len(parts) != 4:
                    continue

                sender_id = int(parts[0])
                target_id = int(parts[1])
                N_sk_share = int(parts[2]) if parts[2] != 'None' else None
                beta_share = int(parts[3]) if parts[3] != 'None' else None

                if target_id != self.id:
                    continue

                decrypted_shares[sender_id] = (
                    (None, beta_share) if sender_id in online_set
                    else (N_sk_share, None)
                )
            except Exception:
                continue

        return decrypted_shares

    def round4_verification(self, aggregated_result: Dict) -> bool:
        """验证阶段 (保持不变)"""
        REQUIRED_KEYS = ["sigma", "A", "B", "L", "Q", "Omega"]
        if not all(k in aggregated_result for k in REQUIRED_KEYS):
            return False

        if not (self.bp.validate_point(aggregated_result["A"]) and
                self.bp.validate_point(aggregated_result["B"], is_g1=False)):
            return False

        try:
            pair1 = self.bp.pair(aggregated_result["A"], self.bp.G2)
            pair2 = self.bp.pair(self.bp.G1, aggregated_result["B"])
            return (self.bp.fq12_eq(pair1, pair2) and
                    aggregated_result["Omega"] == 1)
        except Exception:
            return False
