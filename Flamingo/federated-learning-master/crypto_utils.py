# crypto_utils.py
# !/usr/bin/env python
# -*- coding: utf-8 -*-
"""密码学工具模块，提供了符合Flamingo论文要求的椭圆曲线ElGamal加密、Shamir秘密分享等原语"""

import hashlib
import hmac  # [修正] 必须单独导入 hmac 模块
import secrets
import os
import math
from typing import List, Tuple, Dict, Any, Optional, Union
import numpy as np

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.backends import default_backend

# 定义有限域参数
MODULUS = 2 ** 64
SCALING_FACTOR = 1e4


class SimpleCurve:
    """简化的椭圆曲线类 (NIST P-256 / SECP256R1)"""
    p = 0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff
    a = -3
    b = 0x5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b
    Gx = 0x6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296
    Gy = 0x4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5
    n = 0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551

    @staticmethod
    def inverse(k: int) -> int:
        if k == 0: raise ZeroDivisionError("division by zero")
        return pow(k, SimpleCurve.n - 2, SimpleCurve.n)

    @staticmethod
    def inverse_mod_p(k: int) -> int:
        """求模 p 的逆元（用于坐标运算）"""
        if k == 0: raise ZeroDivisionError("division by zero")
        return pow(k, SimpleCurve.p - 2, SimpleCurve.p)

    @staticmethod
    def add(p1: Optional[Tuple[int, int]], p2: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        if p1 is None: return p2
        if p2 is None: return p1
        (x1, y1), (x2, y2) = p1, p2
        if x1 == x2:
            if y1 != y2: return None  # P + (-P) = 0
            if y1 == 0: return None  # Point at infinity
            # Point doubling
            m = (3 * x1 * x1 + SimpleCurve.a) * SimpleCurve.inverse_mod_p(2 * y1)
        else:
            # Point addition
            m = (y1 - y2) * SimpleCurve.inverse_mod_p(x1 - x2)

        m %= SimpleCurve.p
        x3 = (m * m - x1 - x2) % SimpleCurve.p
        y3 = (m * (x1 - x3) - y1) % SimpleCurve.p
        return (x3, y3)

    @staticmethod
    def neg(p: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        """计算点的加法逆元 -P = (x, -y)"""
        if p is None: return None
        x, y = p
        return (x, (SimpleCurve.p - y) % SimpleCurve.p)

    @staticmethod
    def sub(p1: Optional[Tuple[int, int]], p2: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        """点减法 P1 - P2 = P1 + (-P2)"""
        return SimpleCurve.add(p1, SimpleCurve.neg(p2))

    @staticmethod
    def mult(k: int, p_point: Optional[Tuple[int, int]] = None) -> Optional[Tuple[int, int]]:
        k = k % SimpleCurve.n
        if k == 0: return None
        if p_point is None:
            # Base point multiplication using OpenSSL for speed if possible, else standard
            try:
                priv_key = ec.derive_private_key(k, ec.SECP256R1(), default_backend())
                pub_nums = priv_key.public_key().public_numbers()
                return (pub_nums.x, pub_nums.y)
            except Exception:
                p_point = (SimpleCurve.Gx, SimpleCurve.Gy)

        # Double-and-add implementation
        current = p_point
        result = None
        for bit in bin(k)[2:][::-1]:
            if bit == '1': result = SimpleCurve.add(result, current)
            current = SimpleCurve.add(current, current)
        return result

    @staticmethod
    def point_to_bytes(point: Optional[Tuple[int, int]]) -> bytes:
        if point is None: return b'\x00'
        x, y = point
        try:
            pn = ec.EllipticCurvePublicNumbers(x, y, ec.SECP256R1())
            pk = pn.public_key(default_backend())
            return pk.public_bytes(
                encoding=serialization.Encoding.X962,
                format=serialization.PublicFormat.UncompressedPoint
            )
        except Exception as e:
            raise ValueError(f"Failed to serialize point: {e}")

    @staticmethod
    def bytes_to_point(b: bytes) -> Tuple[int, int]:
        if b == b'\x00': return None
        try:
            pk = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), b)
            pn = pk.public_numbers()
            return (pn.x, pn.y)
        except Exception as e:
            raise ValueError(f"Invalid point bytes: {e}")

    @staticmethod
    def is_on_curve(x: int, y: int) -> bool:
        """验证点是否在曲线上 y^2 = x^3 + ax + b"""
        lhs = (y * y) % SimpleCurve.p
        rhs = (pow(x, 3, SimpleCurve.p) + SimpleCurve.a * x + SimpleCurve.b) % SimpleCurve.p
        return lhs == rhs

    @staticmethod
    def hash_to_curve(data: bytes) -> Tuple[int, int]:
        """
        将字节数据映射到曲线上的点 (Hash-to-Curve)。
        严格遵循论文Section 6: map output of PRF to G.
        这里使用 Try-and-Increment 方法，这是一种确定性的映射方式。
        """
        # P-256 p % 4 == 3, 所以可以使用简单的公式求平方根
        assert SimpleCurve.p % 4 == 3

        counter = 0
        while True:
            # h = SHA256(data || counter)
            digest = hashlib.sha256(data + counter.to_bytes(4, 'big')).digest()
            x = int.from_bytes(digest, 'big') % SimpleCurve.p

            # 计算 y^2 = x^3 + ax + b
            rhs = (pow(x, 3, SimpleCurve.p) + SimpleCurve.a * x + SimpleCurve.b) % SimpleCurve.p

            # 计算 rhs 的平方根: y = rhs^((p+1)/4) mod p
            y = pow(rhs, (SimpleCurve.p + 1) // 4, SimpleCurve.p)

            # 检查 y 是否正确 (y^2 == rhs)
            if (y * y) % SimpleCurve.p == rhs:
                # 找到有效的点 (x, y)
                return (x, y)

            counter += 1
            if counter > 1000:
                raise ValueError("Failed to map hash to curve")


class Polynomial:
    def __init__(self, coeffs: List[int]):
        self.coeffs = coeffs
        self.degree = len(coeffs) - 1

    def evaluate(self, x: int) -> int:
        result = 0
        x_pow = 1
        for coeff in self.coeffs:
            result = (result + coeff * x_pow) % SimpleCurve.n
            x_pow = (x_pow * x) % SimpleCurve.n
        return result

    @staticmethod
    def random(degree: int, intercept: int = None) -> 'Polynomial':
        if intercept is None: intercept = secrets.randbelow(SimpleCurve.n)
        coeffs = [intercept]
        for _ in range(degree): coeffs.append(secrets.randbelow(SimpleCurve.n))
        return Polynomial(coeffs)


class P256ElGamal:
    """
    符合 Flamingo 论文定义的标准 ElGamal 加密 (在 P-256 曲线上)
    Enc(M) = (C0, C1) = (kG, M + kPK)
    Dec(C0, C1) = C1 - sk * C0 = M
    """

    def keygen(self) -> Tuple[bytes, bytes]:
        sk = secrets.randbelow(SimpleCurve.n)
        pk_point = SimpleCurve.mult(sk)
        return sk.to_bytes(32, 'big'), SimpleCurve.point_to_bytes(pk_point)

    def encrypt(self, public_key_bytes: bytes, message_point_bytes: bytes) -> Tuple[bytes, bytes]:
        """
        纯 ElGamal 加密
        输入: 公钥 (bytes), 明文点 M (bytes)
        输出: (C0_bytes, C1_bytes)
        """
        pk_point = SimpleCurve.bytes_to_point(public_key_bytes)
        m_point = SimpleCurve.bytes_to_point(message_point_bytes)

        if pk_point is None or m_point is None:
            raise ValueError("Invalid points for encryption")

        # 随机数 k
        k = secrets.randbelow(SimpleCurve.n)

        # C0 = k * G
        C0_point = SimpleCurve.mult(k)

        # S = k * PK (Shared Secret)
        S_point = SimpleCurve.mult(k, pk_point)

        # C1 = M + S
        C1_point = SimpleCurve.add(m_point, S_point)

        return SimpleCurve.point_to_bytes(C0_point), SimpleCurve.point_to_bytes(C1_point)

    def partial_decrypt(self, private_key_bytes: bytes, c0_bytes: bytes) -> bytes:
        """
        部分解密步骤
        解密器计算 S_u = sk_share * C0
        """
        sk = int.from_bytes(private_key_bytes, 'big')
        C0_point = SimpleCurve.bytes_to_point(c0_bytes)

        if C0_point is None:
            raise ValueError("Invalid ciphertext C0")

        # Partial share = sk * C0
        partial_point = SimpleCurve.mult(sk, C0_point)
        return SimpleCurve.point_to_bytes(partial_point)

    def combine_decryption(self, shares: List[Tuple[int, bytes]], threshold: int, c1_bytes: bytes) -> bytes:
        """
        组合解密步骤
        M = C1 - Sum(lambda_i * S_i)
          = C1 - Sum(lambda_i * sk_i * C0)
          = C1 - (sk * C0)
        """
        if len(shares) < threshold:
            raise ValueError(f"Not enough shares: {len(shares)} < {threshold}")

        selected_shares = shares[:threshold]
        ids = [s[0] for s in selected_shares]
        x_coords = [uid + 1 for uid in ids]

        # 计算拉格朗日系数 (针对 x=0)
        coeffs = CryptoUtils.lagrange_coeffs_for_scalar(x_coords, 0)

        # 重构 Shared Secret S = sk * C0
        S_point_reconstructed = None
        for i, (uid, point_bytes) in enumerate(selected_shares):
            P_i = SimpleCurve.bytes_to_point(point_bytes)
            # 加权: lambda_i * P_i
            weighted_P = SimpleCurve.mult(coeffs[i], P_i)
            S_point_reconstructed = SimpleCurve.add(S_point_reconstructed, weighted_P)

        if S_point_reconstructed is None:
            raise ValueError("Reconstructed point at infinity")

        C1_point = SimpleCurve.bytes_to_point(c1_bytes)

        # M = C1 - S
        M_point = SimpleCurve.sub(C1_point, S_point_reconstructed)

        return SimpleCurve.point_to_bytes(M_point)


class CryptoUtils:
    elgamal_system = P256ElGamal()

    @staticmethod
    def hash_to_int(*args) -> int:
        data = ''.join(str(arg) for arg in args).encode()
        return int(hashlib.sha256(data).hexdigest(), 16)

    @staticmethod
    def map_to_point(data: bytes) -> Tuple[int, int]:
        """将数据映射到曲线点"""
        return SimpleCurve.hash_to_curve(data)

    @staticmethod
    def point_to_hash_seed(point_bytes: bytes) -> int:
        """Paper: 'hash P with SHA256 to obtain... input to PRG'"""
        h = hashlib.sha256(point_bytes).digest()
        return int.from_bytes(h, 'big')

    @staticmethod
    def prg(seed_source: Any, length: int) -> np.ndarray:
        if isinstance(seed_source, int):
            seed_bytes = seed_source.to_bytes((seed_source.bit_length() + 7) // 8 or 1, 'big')
        elif isinstance(seed_source, bytes):
            seed_bytes = seed_source
        else:
            seed_bytes = str(seed_source).encode()
        h = hashlib.sha512(seed_bytes).digest()
        key = h[:32]
        nonce = h[32:48]
        cipher = Cipher(algorithms.AES(key), modes.CTR(nonce), backend=default_backend())
        encryptor = cipher.encryptor()
        total_bytes = length * 8
        zeros = b'\x00' * total_bytes
        keystream = encryptor.update(zeros) + encryptor.finalize()
        return np.frombuffer(keystream, dtype=np.uint64).copy()

    @staticmethod
    def prf(key: bytes, t: int, domain: str = "") -> bytes:
        """返回bytes用于后续 MapToCurve"""
        data = (str(t) + domain).encode()
        # [修正] 使用 hmac.new 而不是 hashlib.hmac.new
        return hmac.new(key, data, hashlib.sha256).digest()

    @staticmethod
    def elgamal_keygen() -> Tuple[bytes, bytes]:
        return CryptoUtils.elgamal_system.keygen()

    @staticmethod
    def generate_signing_keys() -> Tuple[bytes, bytes]:
        """生成用于ECDSA签名的独立密钥对"""
        private_key = ec.generate_private_key(ec.SECP256R1(), default_backend())
        # 导出私钥为32字节大端整数
        private_bytes = private_key.private_numbers().private_value.to_bytes(32, 'big')
        # 导出公钥为X9.62格式
        public_bytes = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.X962,
            format=serialization.PublicFormat.UncompressedPoint
        )
        return private_bytes, public_bytes

    @staticmethod
    def elgamal_encrypt(public_key: bytes, message_point_bytes: bytes) -> Tuple[bytes, bytes]:
        return CryptoUtils.elgamal_system.encrypt(public_key, message_point_bytes)

    @staticmethod
    def elgamal_partial_decrypt(private_key: bytes, c0: bytes) -> bytes:
        return CryptoUtils.elgamal_system.partial_decrypt(private_key, c0)

    @staticmethod
    def elgamal_combine_decryption(shares: List[Tuple[int, bytes]], threshold: int, c1: bytes) -> bytes:
        return CryptoUtils.elgamal_system.combine_decryption(shares, threshold, c1)

    @staticmethod
    def elgamal_decrypt_scalar_share(private_key_scalar: int, c0: bytes) -> bytes:
        """解密器使用标量私钥份额进行部分解密"""
        priv_bytes = private_key_scalar.to_bytes(32, 'big')
        return CryptoUtils.elgamal_system.partial_decrypt(priv_bytes, c0)

    @staticmethod
    def get_pubkey_from_scalar(scalar: int) -> bytes:
        return SimpleCurve.point_to_bytes(SimpleCurve.mult(scalar))

    @staticmethod
    def lagrange_coeffs_for_scalar(x_values: List[int], x: int = 0) -> List[int]:
        n = SimpleCurve.n
        coeffs = []
        for i in range(len(x_values)):
            numerator, denominator = 1, 1
            for j in range(len(x_values)):
                if i != j:
                    numerator = (numerator * (x - x_values[j])) % n
                    denominator = (denominator * (x_values[i] - x_values[j])) % n
            coeffs.append((numerator * SimpleCurve.inverse(denominator)) % n)
        return coeffs

    @staticmethod
    def shamir_share(secret: int, threshold: int, num_shares_or_ids: Union[int, List[int]]) -> Dict[int, int]:
        poly = Polynomial.random(threshold - 1, intercept=secret)
        shares = {}
        if isinstance(num_shares_or_ids, int):
            ids = list(range(num_shares_or_ids))
        else:
            ids = num_shares_or_ids
        for uid in ids:
            shares[uid] = poly.evaluate(uid + 1)
        return shares

    @staticmethod
    def shamir_reconstruct(shares: List[Tuple[int, int]]) -> int:
        x_coords = [sid + 1 for sid, _ in shares]
        y_values = [val for _, val in shares]
        coeffs = CryptoUtils.lagrange_coeffs_for_scalar(x_coords, 0)
        secret = 0
        for i in range(len(shares)):
            term = (y_values[i] * coeffs[i]) % SimpleCurve.n
            secret = (secret + term) % SimpleCurve.n
        return secret

    @staticmethod
    def sign(private_key_bytes: bytes, message: bytes) -> bytes:
        """
        使用私钥对消息进行数字签名 (ECDSA)
        """
        try:
            private_int = int.from_bytes(private_key_bytes, 'big')
            private_key_obj = ec.derive_private_key(private_int, ec.SECP256R1(), default_backend())
            if not isinstance(message, bytes):
                raise TypeError("Message to sign must be bytes")

            signature = private_key_obj.sign(message, ec.ECDSA(hashes.SHA256()))
            return signature
        except Exception as e:
            # print(f"Signing error: {e}")
            return b''

    @staticmethod
    def verify(public_key_bytes: bytes, message: bytes, signature: bytes) -> bool:
        """
        验证数字签名 (ECDSA)
        """
        try:
            public_key_obj = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), public_key_bytes)
            if not isinstance(message, bytes):
                raise TypeError("Message to verify must be bytes")

            public_key_obj.verify(signature, message, ec.ECDSA(hashes.SHA256()))
            return True
        except Exception as e:
            return False

    @staticmethod
    def derive_sym_key(my_sk_bytes: bytes, peer_pk_bytes: bytes) -> bytes:
        try:
            my_sk_int = int.from_bytes(my_sk_bytes, 'big')
            my_sk_obj = ec.derive_private_key(my_sk_int, ec.SECP256R1(), default_backend())
            peer_pk_obj = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), peer_pk_bytes)
            shared_secret = my_sk_obj.exchange(ec.ECDH(), peer_pk_obj)
            derived_key = hashlib.sha256(shared_secret).digest()
            return derived_key
        except Exception as e:
            raise ValueError(f"ECDH Key derivation failed: {e}")

    @staticmethod
    def aes_encrypt(key: bytes, plaintext: Union[int, bytes]) -> bytes:
        """
        AES-GCM 加密 (用于个体掩码，符合论文 SymAuthEnc)
        支持 int 或 bytes 输入。如果是 int，则转换为最小字节表示。
        """
        aesgcm = AESGCM(key)
        nonce = os.urandom(12)

        if isinstance(plaintext, int):
            data = plaintext.to_bytes((plaintext.bit_length() + 7) // 8 or 1, 'big')
        elif isinstance(plaintext, bytes):
            data = plaintext
        else:
            raise TypeError("Plaintext must be int or bytes")

        ciphertext = aesgcm.encrypt(nonce, data, None)
        return nonce + ciphertext

    @staticmethod
    def aes_decrypt(key: bytes, ciphertext: bytes) -> bytes:
        """
        AES-GCM 解密
        返回原始 bytes。调用者如果知道这是 int，可以自行转换。
        """
        aesgcm = AESGCM(key)
        nonce = ciphertext[:12]
        ct = ciphertext[12:]
        try:
            data = aesgcm.decrypt(nonce, ct, None)
            return data
        except Exception as e:
            raise ValueError("AES Decryption failed") from e


class GraphUtils:
    """[新增] 用于统一图生成的工具类，供Server、Client和Decryptor共同使用，确保验证一致性"""

    @staticmethod
    def generate_graph(clients_list: List[int], graph_seed: int) -> Dict[int, List[int]]:
        clients_list = sorted([int(x) for x in clients_list])
        graph = {u: [] for u in clients_list}
        n = len(clients_list)
        if n < 2: return graph

        if n <= 5:
            epsilon = 1.0
        else:
            epsilon = min(1.0, 4.0 * math.log(n) / n)

        threshold = int(epsilon * 1_000_000)

        for i in clients_list:
            for j in clients_list:
                if i == j: continue

                # 双向边缘检查，必须确定性且各方一致
                prf_input_fwd = f"{graph_seed}_{i}_{j}"
                val_fwd = CryptoUtils.hash_to_int(prf_input_fwd) % 1_000_000
                is_fwd_edge = val_fwd < threshold

                prf_input_bwd = f"{graph_seed}_{j}_{i}"
                val_bwd = CryptoUtils.hash_to_int(prf_input_bwd) % 1_000_000
                is_bwd_edge = val_bwd < threshold

                if is_fwd_edge or is_bwd_edge:
                    if j not in graph[i]:
                        graph[i].append(j)
        return graph

    @staticmethod
    def check_connectivity(graph: Dict[int, List[int]], subset_nodes: List[int]) -> bool:
        """检查子图连通性 (BFS)"""
        if not subset_nodes:
            return True

        # 仅考虑子集内部的边
        subset_set = set(subset_nodes)

        # 构建子图
        subgraph = {u: [] for u in subset_nodes}
        for u in subset_nodes:
            original_neighbors = graph.get(u, [])
            for v in original_neighbors:
                if v in subset_set:
                    subgraph[u].append(v)

        start_node = subset_nodes[0]
        visited = {start_node}
        queue = [start_node]

        while queue:
            curr = queue.pop(0)
            neighbors = subgraph.get(curr, [])
            for neighbor in neighbors:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        return len(visited) == len(subset_nodes)


class DistributedKeyGeneration:
    def __init__(self, decryptor_ids: List[int], threshold: int):
        self.decryptor_ids = decryptor_ids
        self.threshold = threshold
        self.n = SimpleCurve.n

    def run_dkg(self) -> Tuple[bytes, Dict[int, int], List[int]]:
        print(f"DKG: 为 {len(self.decryptor_ids)} 个参与者启动，阈值={self.threshold}")
        dealer_data = {}
        for idx, uid in enumerate(self.decryptor_ids):
            z_i = secrets.randbelow(self.n)
            poly = Polynomial.random(self.threshold - 1, intercept=z_i)
            shares_sent = {}
            for peer_id in self.decryptor_ids:
                shares_sent[peer_id] = poly.evaluate(peer_id + 1)
            dealer_data[uid] = {'secret_contribution': z_i, 'shares_sent': shares_sent}

        QUAL = sorted(self.decryptor_ids)
        final_key_shares = {uid: 0 for uid in QUAL}
        global_secret_scalar = 0
        for i in QUAL:
            global_secret_scalar = (global_secret_scalar + dealer_data[i]['secret_contribution']) % self.n
            for j in QUAL:
                s_ij = dealer_data[i]['shares_sent'][j]
                final_key_shares[j] = (final_key_shares[j] + s_ij) % self.n

        pk_global_point = SimpleCurve.mult(global_secret_scalar)
        pk_global_bytes = SimpleCurve.point_to_bytes(pk_global_point)
        print(f"DKG: 全局公钥已生成 (前10字节: {pk_global_bytes[:10].hex()})")
        return pk_global_bytes, final_key_shares, QUAL