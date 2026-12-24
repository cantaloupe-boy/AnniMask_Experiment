from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.backends import default_backend
import numpy as np
import torch
from typing import Dict, Tuple, Any
import gmpy2
from gmpy2 import mpz

class CryptoUtils:
    def __init__(self):
        self.backend = default_backend()

    def generate_key_pair(self) -> Tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey]:
        """生成RSA密钥对"""
        private_key = rsa.generate_private_key(
            public_exponent=65537,
            key_size=1024,
            backend=self.backend
        )
        return private_key, private_key.public_key()

    def sign_data(self, private_key, data: bytes) -> bytes:
        """
        使用私钥对数据进行签名
        
        Args:
            private_key: 签名私钥
            data: 要签名的原始数据(bytes)
            
        Returns:
            签名结果(bytes)
        """
        return private_key.sign(
            data,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH
            ),
            hashes.SHA256()
        )

    def verify_signature(self, public_key, message: bytes, signature: bytes) -> bool:
        """
        验证签名有效性
        
        Args:
            public_key: 验证公钥
            message: 原始消息(bytes)
            signature: 待验证签名(bytes)
            
        Returns:
            验证结果(bool)
        """
        try:
            public_key.verify(
                signature,
                message,
                padding.PSS(
                    mgf=padding.MGF1(hashes.SHA256()),
                    salt_length=padding.PSS.MAX_LENGTH
                ),
                hashes.SHA256()
            )
            return True
        except Exception:
            return False

    def generate_hash_params(self) -> Dict:
        """
        生成线性同态哈希参数
        
        使用 256 位素数 (用户请求)
        prime = next_prime(2^255)
        """
        return {
            'prime': 57896044618658097711785492504343953926634992332820282019728792003956564820063,
            'generator': 7
        }


class LinearHomomorphicHash:
    """
    线性同态哈希函数实现
    
    数学定义：H(x_1, x_2, ..., x_n) = ∏_{i=1}^{n} g^{x_i} mod p
    
    同态性质：H(x + y) = H(x) * H(y) mod p
    
    使用 gmpy2 库进行高效的大整数模幂运算
    """
    
    # 类级别的缓存，避免重复预计算
    _base_cache: Dict[Tuple[int, int, int], mpz] = {}
    
    def __init__(self, prime: int, generator: int, dim: int):
        """
        初始化线性同态哈希函数
        
        Args:
            prime: 大素数 p
            generator: 生成元 g
            dim: 向量维度（本实现中不使用预计算基向量，而是使用简化版本）
        """
        self.prime = mpz(prime)
        self.generator = mpz(generator)
        self.dim = dim
        # 精度因子：将浮点数缩放为整数
        self.scale_factor = 1000
    
    def __call__(self, tensor: torch.Tensor) -> int:
        """
        计算张量的线性同态哈希值
        
        实现：H(x) = g^{sum(scaled_x)} mod p
        
        Args:
            tensor: 输入张量
            
        Returns:
            哈希值（整数）
        """
        # 将张量展平为一维向量
        vec = tensor.detach().cpu().flatten().numpy()
        
        # 将浮点数缩放为整数并求和
        # 使用模运算防止指数过大
        total_exponent = mpz(0)
        phi_p = self.prime - 1  # 欧拉函数 φ(p) = p - 1 (p为素数)
        
        for x in vec:
            # 缩放并取整
            scaled = int(round(float(x) * self.scale_factor))
            # 对指数取模以保持在合理范围内（费马小定理：g^(p-1) ≡ 1 mod p）
            total_exponent = (total_exponent + mpz(scaled)) % phi_p
        
        # 计算 g^total_exponent mod p
        result = gmpy2.powmod(self.generator, total_exponent, self.prime)
        
        return int(result)
    
    def homomorphic_add(self, h1: int, h2: int) -> int:
        """
        同态加法运算（实际为模乘法）
        
        由于 H(x+y) = g^{x+y} = g^x * g^y = H(x) * H(y)
        所以向量加法对应哈希值的乘法
        
        Args:
            h1: 第一个哈希值
            h2: 第二个哈希值
            
        Returns:
            组合后的哈希值
        """
        return int((mpz(h1) * mpz(h2)) % self.prime)


def test_linear_homomorphic_hash():
    """测试线性同态哈希函数"""
    print("=" * 50)
    print("线性同态哈希测试 (使用 gmpy2)")
    print("=" * 50)
    
    # 初始化
    crypto = CryptoUtils()
    params = crypto.generate_hash_params()
    dim = 5
    
    print(f"\n参数配置:")
    print(f"  素数 p: {params['prime']}")
    print(f"  生成元 g: {params['generator']}")
    print(f"  维度: {dim}")
    
    hash_func = LinearHomomorphicHash(params['prime'], params['generator'], dim)
    
    # 测试数据
    vec1 = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    vec2 = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    
    print("\n" + "-" * 40)
    print("测试1: 基本哈希计算")
    print("-" * 40)
    h1 = hash_func(vec1)
    h2 = hash_func(vec2)
    print(f"  vec1 = {vec1.tolist()}")
    print(f"  H(vec1) = {h1}")
    print(f"  vec2 = {vec2.tolist()}")
    print(f"  H(vec2) = {h2}")
    
    print("\n" + "-" * 40)
    print("测试2: 同态性验证")
    print("-" * 40)
    vec_sum = vec1 + vec2
    h_direct = hash_func(vec_sum)
    h_homomorphic = hash_func.homomorphic_add(h1, h2)
    print(f"  vec1 + vec2 = {vec_sum.tolist()}")
    print(f"  H(vec1 + vec2) 直接计算 = {h_direct}")
    print(f"  H(vec1) * H(vec2) mod p = {h_homomorphic}")
    print(f"  同态验证: {'✓ 通过' if h_direct == h_homomorphic else '✗ 失败'}")
    
    print("\n" + "-" * 40)
    print("测试3: 零向量验证")
    print("-" * 40)
    zero_vec = torch.zeros(dim)
    h_zero = hash_func(zero_vec)
    print(f"  H(0) = {h_zero}")
    print(f"  期望值: 1 (因为 g^0 = 1)")
    print(f"  验证: {'✓ 通过' if h_zero == 1 else '✗ 失败'}")
    
    print("\n" + "-" * 40)
    print("测试4: 一致性验证")
    print("-" * 40)
    h1_again = hash_func(vec1)
    print(f"  第一次 H(vec1) = {h1}")
    print(f"  第二次 H(vec1) = {h1_again}")
    print(f"  一致性验证: {'✓ 通过' if h1 == h1_again else '✗ 失败'}")
    
    print("\n" + "=" * 50)
    all_passed = (h_direct == h_homomorphic) and (h_zero == 1) and (h1 == h1_again)
    print(f"总体结果: {'所有测试通过!' if all_passed else '存在测试失败'}")
    print("=" * 50)


if __name__ == "__main__":
    test_linear_homomorphic_hash()
