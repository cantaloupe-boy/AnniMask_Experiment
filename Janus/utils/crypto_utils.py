"""
高级密码学工具模块

该模块提供更安全、更可靠的密码学原语，用于替换自实现的密码学组件
"""

from Crypto.Util.number import inverse, getPrime, isPrime, long_to_bytes, bytes_to_long
from Crypto.Random.random import randint
from Crypto.Random import get_random_bytes
import secrets
import hashlib
import hmac


class SecurePRG:
    """
    安全伪随机生成器
    使用加密安全的哈希函数生成确定性伪随机序列
    """
    
    @staticmethod
    def generate_int_sequence(seed, length, min_val=0, max_val=2**64):
        """
        生成指定长度的整数序列
        
        Args:
            seed (int): 随机种子
            length (int): 序列长度
            min_val (int): 最小值
            max_val (int): 最大值
            
        Returns:
            list: 整数序列
        """
        result = []
        for i in range(length):
            # 使用HMAC-SHA256生成安全的伪随机值
            input_bytes = f"{seed}_{i}".encode('utf-8')
            hmac_digest = hmac.new(input_bytes, b'', hashlib.sha256).digest()
            rand_int = int.from_bytes(hmac_digest, byteorder='big')
            # 映射到指定范围
            mapped_int = min_val + (rand_int % (max_val - min_val))
            result.append(mapped_int)
        return result
    
    @staticmethod
    def generate_float_sequence(seed, length):
        """
        生成指定长度的浮点数序列
        
        Args:
            seed (int): 随机种子
            length (int): 序列长度
            
        Returns:
            list: 浮点数序列 [0, 1) 区间
        """
        result = []
        for i in range(length):
            # 使用HMAC-SHA256生成安全的伪随机值
            input_bytes = f"{seed}_{i}".encode('utf-8')
            hmac_digest = hmac.new(input_bytes, b'', hashlib.sha256).digest()
            rand_int = int.from_bytes(hmac_digest[:8], byteorder='big')
            rand_float = (rand_int % 1000000000) / 1000000000.0
            result.append(rand_float)
        return result


class SecureElGamal:
    """
    安全的ElGamal加密实现
    使用预定义的安全参数和更安全的随机数生成
    """
    
    # RFC 3526 Group 14 (2048-bit) 素数定义
    MOD_P = int(
        "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1"
        "29024E088A67CC74020BBEA63B139B22514A08798E3404DD"
        "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
        "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
        "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D"
        "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
        "83655D23DCA3AD961C62F356208552BB9ED529077096966D"
        "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
        "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9"
        "DE2BCBF6955817183995497CEA956AE515D2261898FA0510"
        "15728E5A8AACAA68FFFFFFFFFFFFFFFF", 16
    )
    
    # 生成元
    G_BASE = 2

    @classmethod
    def keygen(cls):
        """
        生成ElGamal密钥对
        
        Returns:
            tuple: (sk, pk) 私钥和公钥
        """
        # 使用secrets生成安全的私钥
        sk = secrets.randbelow(cls.MOD_P - 4) + 2  # 范围 [2, MOD_P-3]
        pk = pow(cls.G_BASE, sk, cls.MOD_P)
        return sk, pk

    @classmethod
    def encrypt(cls, pk, message_int):
        """
        ElGamal加密
        
        Args:
            pk (int): 公钥
            message_int (int): 待加密的消息
            
        Returns:
            tuple: (c1, c2) 密文对
        """
        # 使用secrets生成安全的临时密钥
        y = secrets.randbelow(cls.MOD_P - 4) + 2  # 范围 [2, MOD_P-3]
        s = pow(pk, y, cls.MOD_P)
        c1 = pow(cls.G_BASE, y, cls.MOD_P)
        c2 = (message_int * s) % cls.MOD_P
        return c1, c2

    @classmethod
    def decrypt(cls, sk, ciphertext):
        """
        ElGamal解密
        
        Args:
            sk (int): 私钥
            ciphertext (tuple): 密文对 (c1, c2)
            
        Returns:
            int: 解密的消息
        """
        c1, c2 = ciphertext
        s = pow(c1, sk, cls.MOD_P)
        s_inv = inverse(s, cls.MOD_P)  # 使用PyCryptodome的模逆函数
        m = (c2 * s_inv) % cls.MOD_P
        return m


class SecureModularArithmetic:
    """
    安全的模运算工具类
    提供经过验证的安全模运算函数
    """
    
    @staticmethod
    def mod_inverse(a, m):
        """
        计算模逆元
        
        Args:
            a (int): 待求逆元的数
            m (int): 模数
            
        Returns:
            int: 模逆元
        """
        return inverse(a, m)
    
    @staticmethod
    def safe_mod_exp(base, exponent, modulus):
        """
        安全的模幂运算，处理负指数
        
        Args:
            base (int): 底数
            exponent (int): 指数
            modulus (int): 模数
            
        Returns:
            int: (base^exponent) mod modulus
        """
        if exponent < 0:
            # 对于负指数，先计算正指数的逆元
            positive_result = pow(base, -exponent, modulus)
            return inverse(positive_result, modulus)
        return pow(base, exponent, modulus)


class DeterministicGenerator:
    """
    确定性生成元生成器
    使用安全哈希函数生成确定性的生成元
    """
    
    MOD_P = int(
        "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1"
        "29024E088A67CC74020BBEA63B139B22514A08798E3404DD"
        "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
        "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
        "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D"
        "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
        "83655D23DCA3AD961C62F356208552BB9ED529077096966D"
        "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
        "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9"
        "DE2BCBF6955817183995497CEA956AE515D2261898FA0510"
        "15728E5A8AACAA68FFFFFFFFFFFFFFFF", 16
    )
    
    @classmethod
    def get_generator(cls, index):
        """
        根据索引生成确定性的生成元
        
        Args:
            index (int): 生成元索引
            
        Returns:
            int: 生成元
        """
        input_bytes = f"Janus_Generator_{index}".encode('utf-8')
        # 使用SHA-256生成安全的哈希值
        digest = hashlib.sha256(input_bytes).digest()
        g_i = int.from_bytes(digest, byteorder='big') % cls.MOD_P
        # 确保生成元大于1
        if g_i <= 1:
            g_i = 3
        return g_i