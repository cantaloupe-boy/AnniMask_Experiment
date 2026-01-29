import os
from typing import Dict, Any
from Crypto.Random import get_random_bytes
from .crypto_utils import DiffieHellmanKeyAgreement
import loguru

class TrustedAuthority:
    """
    修正后的可信第三方(TA)实现，仅负责：
    1. 为每个客户端生成两对公私钥：
       - 掩码生成密钥对 (N_n^PK, N_n^SK)
       - 密钥协商密钥对 (P_n^PK, P_n^SK)
    2. 生成系统级密钥：
       - 同态哈希函数密钥 (δ, ρ)
       - 伪随机函数密钥 K = (K1, K2)
    """

    def __init__(self, q: int):
        """初始化方法保持不变"""
        self.q = q
        # 限制delta和rho的范围防止溢出
        self.delta = self._generate_safe_scalar(q)
        self.rho = self._generate_safe_scalar(q)
        self.K1 = get_random_bytes(32)
        self.K2 = get_random_bytes(32)
        self.client_keys = {}

    def _generate_safe_scalar(self, q: int) -> int:
        """生成安全的随机数（限制范围）"""
        max_val = min(q, 2 ** 32)  # 限制最大值防止溢出
        return int.from_bytes(os.urandom(4), 'big') % max_val + 1

    def generate_client_keys(self, client_id: int) -> Dict[str, Any]:
        """确保生成的密钥格式统一"""
        # 掩码密钥（始终为整数）
        N_sk = self._generate_safe_scalar(self.q)
        N_pk = pow(2, N_sk, self.q)

        # 密钥协商密钥（明确指定类型）
        dh = DiffieHellmanKeyAgreement()

        # 统一使用EC密钥（更安全）
        P_sk, P_pk = dh.generate_keys(key_type="ec")

        # 确保私钥是整数（不是bytes）
        if isinstance(P_sk, bytes):
            P_sk = int.from_bytes(P_sk, 'big')

        return {
            "masking": {
                "public": int(N_pk),
                "private": int(N_sk)
            },
            "key_agreement": {
                "public": P_pk,  # EC点 (x,y)
                "private": int(P_sk)  # 明确转换为int
            }
        }

    def get_system_parameters(self) -> Dict[str, Any]:
        """
        获取系统公共参数

        返回:
            {
                "q": 素数阶,
                "homomorphic_hash": {
                    "delta": δ,
                    "rho": ρ
                },
                "prf_keys": {
                    "K1": K1,
                    "K2": K2
                }
            }
        """
        return {
            "q": self.q,
            "homomorphic_hash": {
                "delta": self.delta,
                "rho": self.rho
            },
            "prf_keys": {
                "K1": self.K1,
                "K2": self.K2
            }
        }


# 示例用法
if __name__ == "__main__":
    # 示例参数
    PRIME_ORDER = 2 ** 127 - 1  # 示例素数

    # 初始化可信第三方
    ta = TrustedAuthority(PRIME_ORDER)

    # 为客户端1生成密钥材料
    client1_keys = ta.generate_client_keys(1)
    loguru.logger.info("客户端1密钥材料:")
    loguru.logger.info(f"- 掩码公钥: {client1_keys['masking']['public']}")
    loguru.logger.info(f"- 掩码私钥: {client1_keys['masking']['private']}")
    loguru.logger.info(f"- 协商公钥: {client1_keys['key_agreement']['public']}")
    loguru.logger.info(f"- 协商私钥: {client1_keys['key_agreement']['private']}")

    # 获取系统参数
    system_params = ta.get_system_parameters()
    loguru.logger.info("\n系统参数:")
    loguru.logger.info(f"- 素数阶 q: {system_params['q']}")
    loguru.logger.info(
        f"- 同态哈希密钥: δ={system_params['homomorphic_hash']['delta']}, ρ={system_params['homomorphic_hash']['rho']}")
    loguru.logger.info(f"- PRF密钥: K1={system_params['prf_keys']['K1'].hex()}, K2={system_params['prf_keys']['K2'].hex()}")