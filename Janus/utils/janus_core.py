"""
Janus协议核心库模块

该模块实现了Janus协议所需的核心密码学原语，包括：
1. 向量承诺方案(Vector Commitment)
2. ElGamal公钥加密系统
3. 安全伪随机数生成器
4. 向量运算辅助函数
"""

# 导入随机数生成模块，用于生成加密所需的随机数
import random
# 导入哈希算法模块，用于生成确定性的生成元
import hashlib
# 导入系统相关模块，虽然未直接使用但在某些情况下可能需要
import sys
# 导入多进程处理模块，用于并行计算提升性能
from multiprocessing import Pool, cpu_count
# 导入日期时间模块，用于记录日志时间
import datetime

# 导入PyCryptodome库，提供更安全的密码学原语
from Crypto.Util.number import inverse, getPrime, isPrime, long_to_bytes, bytes_to_long
from Crypto.Random.random import randint
from Crypto.Random import get_random_bytes
import secrets  # 使用更安全的随机数生成器

# 从新的安全工具模块导入
from utils.crypto_utils import SecurePRG, SecureElGamal, SecureModularArithmetic, DeterministicGenerator

CRYPTO_AVAILABLE = True

def _compute_chunk_commitment(args):
    """
    计算向量承诺的一个分块
    
    Args:
        args (tuple): 包含以下元素的元组:
            - start_index (int): 分块起始索引
            - chunk (list): 当前分块的数据
            - scale (int): 缩放因子，用于浮点数转整数
            - mod_p (int): 模数P
            - use_quant (bool): 是否使用量化
    
    Returns:
        int: 当前分块的承诺值
    """
    # 从参数元组中解包各个参数
    start_index, chunk, scale, mod_p, use_quant = args
    # 初始化局部承诺值为1（乘法单位元）
    partial_commitment = 1

    # 遍历当前分块中的每一个元素
    for i, val in enumerate(chunk):
        # 计算实际索引位置
        real_index = start_index + i

        # 1. 生成生成元g_i
        # 使用安全的确定性生成器
        g_i = DeterministicGenerator.get_generator(real_index)

        # 2. 处理指数部分
        # 根据是否使用量化决定如何处理数值
        if use_quant:
            # 如果使用量化，则将浮点数乘以缩放因子转换为整数
            val_int = int(val * scale)
        else:
            # 如果不使用量化，则直接转换为整数
            val_int = int(val)

        # 对指数取模(mod_p - 1)，这是由于费马小定理的要求
        exp = val_int % (mod_p - 1)

        # 3. 执行模幂运算 g_i^exp mod P
        # 计算g_i的exp次幂模mod_p的结果
        term = pow(g_i, exp, mod_p)
        # 将结果累乘到局部承诺值中
        partial_commitment = (partial_commitment * term) % mod_p

    # 返回当前分块的承诺值
    return partial_commitment


class JanusCore:
    """
    Janus协议核心类
    
    该类封装了Janus协议所需的全部密码学原语，包括：
    1. 基于RFC 3526标准的2048位素数群
    2. 向量承诺方案(SHC - Structured Hash Commitment)
    3. ElGamal公钥加密系统
    4. 安全伪随机数生成器
    5. 向量运算辅助函数
    """

    # RFC 3526 Group 14 (2048-bit) 素数定义
    # 这是一个2048位的大素数，用作模数P，以提供足够的安全性
    _RFC3526_2048_HEX = (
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
        "15728E5A8AACAA68FFFFFFFFFFFFFFFF"
    )
    
    # RFC 3526 Group 5 (1024-bit) 素数定义
    # 这是一个1024位的大素数，用于性能测试
    _RFC3526_1024_HEX = (
        "EEAF0AB9ADB38DD69C33F80AFA8FC5E86072618775FF3C0B"
        "9EA2314C9C256576D674DF7496EA81D3383B4813D692C6E0"
        "E0D5D8E250B98BE48E495C1D6089DAD15DC7D7B46154D6B6"
        "CE8EF4AD69B15D4982559B297BCF1885C529F566660E57EC"
        "68EDBC3C05726CC02FD4CBF4976EAA9AFD5138FE8376435B"
        "9FC61D2FC0EB06E3"
    )
    
    # 根据参数设置MOD_P
    _prime_bits = 2048  # 默认值
    _RFC3526_HEX_CUR = _RFC3526_2048_HEX  # 默认使用2048位
    MOD_P = int(_RFC3526_HEX_CUR, 16)
    # 生成元G_BASE，固定为2，用于ElGamal加密系统
    G_BASE = 2
    
    @classmethod
    def initialize_with_prime_bits(cls, prime_bits):
        """
        根据参数初始化素数位数
        
        Args:
            prime_bits (int): 素数位数，可选1024或2048
        """
        if prime_bits == 1024:
            cls._prime_bits = 1024
            cls._RFC3526_HEX_CUR = cls._RFC3526_1024_HEX
            cls.MOD_P = int(cls._RFC3526_HEX_CUR, 16)
        elif prime_bits == 2048:
            cls._prime_bits = 2048
            cls._RFC3526_HEX_CUR = cls._RFC3526_2048_HEX
            cls.MOD_P = int(cls._RFC3526_HEX_CUR, 16)
        else:
            raise ValueError(f"不支持的素数位数: {prime_bits}, 仅支持1024或2048")

    # H_BASE的十六进制表示，用于承诺方案中的盲化因子
    # 这是一个固定的基元素，用于在向量承诺中添加随机性
    _H_HEX = (
        "243F6A8885A308D313198A2E03707344A4093822299F31D0"
        "082EFA98EC4E6C89452821E638D01377BE5466CF34E90C6C"
        "C0AC29B7C97C50DD3F84D5B5B54709179216D5D98979FB1B"
        "D1310BA698DFB5AC2FFD72DBD6589C131334E5FBFA8"
    )
    # 将H_BASE转换为大整数并模P
    H_BASE = int(_H_HEX, 16) % MOD_P
    
    # 预处理的生成元缓存，用于存储已经计算过的生成元以提高效率
    _generator_cache = {}
    # 缓存的最大大小，防止内存占用过多
    _max_cache_size = 10000

    @classmethod
    def _initialize_generator_cache(cls, size):
        """
        预处理并缓存指定数量的生成元
        
        Args:
            size (int): 需要预处理和缓存的生成元数量
        """
        # 打印日志信息，显示正在预处理生成元
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [系统] 预处理 {size} 个生成元...")
        # 循环调用_get_generator_cached方法生成并缓存指定数量的生成元
        for i in range(size):
            cls._get_generator_cached(i)
        # 打印日志信息，显示生成元预处理完成
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [系统] 生成元预处理完成")

    @classmethod
    def _get_generator_cached(cls, index):
        """
        带缓存的生成元获取方法
        
        Args:
            index (int): 生成元索引
            
        Returns:
            int: 生成元g_i
        """
        # 如果已经在缓存中，直接返回缓存的生成元
        if index in cls._generator_cache:
            return cls._generator_cache[index]
            
        # 如果缓存已满，删除一部分旧的条目以腾出空间
        if len(cls._generator_cache) >= cls._max_cache_size:
            # 计算需要删除的条目数量（一半）
            keys_to_remove = list(cls._generator_cache.keys())[:cls._max_cache_size//2]
            # 删除选定的旧条目
            for key in keys_to_remove:
                del cls._generator_cache[key]
        
        # 生成新的生成元
        # 构造用于生成确定性生成元的输入字符串
        input_bytes = f"Janus_Generator_{index}".encode('utf-8')
        # 使用更安全的SHA-256哈希算法生成摘要
        digest = hashlib.sha256(input_bytes).digest()
        # 将摘要转换为大整数并模MOD_P
        g_i = int.from_bytes(digest, byteorder='big') % cls.MOD_P
        # 确保生成元大于1，如果小于等于1则设置为3
        if g_i <= 1: 
            g_i = 3
            
        # 将新生成的生成元存入缓存
        cls._generator_cache[index] = g_i
        # 返回生成元
        return g_i

    @staticmethod
    def get_generator(index):
        """
        根据索引生成确定性的生成元
        
        Args:
            index (int): 生成元索引
            
        Returns:
            int: 生成元g_i
        """
        # 使用安全的确定性生成器
        return DeterministicGenerator.get_generator(index)

    @staticmethod
    def mod_inverse(a, m):
        """
        计算模逆元 a^(-1) mod m
        
        使用PyCryptodome库的inverse函数
        
        Args:
            a (int): 待求逆元的数
            m (int): 模数
            
        Returns:
            int: a在模m下的逆元
        """
        # 使用安全的模运算工具
        return SecureModularArithmetic.mod_inverse(a, m)

    # --- 向量承诺 (SHC - Structured Hash Commitment) ---
    @staticmethod
    def vector_commit(vector, r, scale=100000, use_quantization=True, commitment_ratio=1.0):
        """
        计算向量承诺 C = (∏ g_i^{v_i}) * h^r mod P
        
        注意：为了支持SHC的分离特性，此方法现在返回完整承诺和致盲部分。
        可选择仅对向量的前commitment_ratio比例的元素进行承诺计算。

        Args:
            vector (list): 待承诺的向量
            r (int): 致盲因子
            scale (int): 缩放因子，用于浮点数转整数，默认为100000
            use_quantization (bool): 是否启用量化，True表示输入为浮点数，False表示输入已为整数
            commitment_ratio (float): 计算承诺的维度比例，范围[0, 1]，默认为1.0（全部维度）

        Returns:
            tuple: (final_commitment, blinder_term)
                   final_commitment: 完整承诺值 C
                   blinder_term: 致盲部分 C_r = h^r
        """
        # 计算致盲部分 (h^r)
        r_exp = r % (JanusCore.MOD_P - 1)
        h_term = pow(JanusCore.H_BASE, r_exp, JanusCore.MOD_P)
        
        # 根据承诺比例确定实际参与承诺计算的向量部分
        if commitment_ratio < 1.0:
            # 计算需要承诺的元素数量
            commitment_size = max(1, int(len(vector) * commitment_ratio))
            # 取向量的前commitment_size个元素
            vector_to_commit = vector[:commitment_size]
        else:
            # 如果承诺比例为1.0或更大，使用整个向量
            vector_to_commit = vector
        
        # 对于小规模向量，使用单线程处理以减少开销
        if len(vector_to_commit) < 1000:
            return JanusCore._vector_commit_single(vector_to_commit, r, scale, use_quantization)

        # 获取CPU核心数，确定并行处理的进程数，保留一个核心用于系统
        num_processes = max(1, cpu_count() - 1)
        # 计算每个分块的大小，确保至少为1
        chunk_size = max(100, len(vector_to_commit) // num_processes)  # 增加最小分块大小以减少进程开销

        # 构造并行处理任务列表
        tasks = []
        # 按照分块大小将向量分割成多个任务
        for i in range(0, len(vector_to_commit), chunk_size):
            # 分割向量为多个分块
            chunk = vector_to_commit[i: i + chunk_size]
            # 添加任务参数元组
            tasks.append((i, chunk, scale, JanusCore.MOD_P, use_quantization))

        # 创建进程池并行计算各分块的承诺值
        with Pool(processes=num_processes) as pool:
            # 使用进程池并行执行_compute_chunk_commitment函数
            partial_results = pool.map(_compute_chunk_commitment, tasks)

        # 聚合各分块的承诺值
        # 初始化消息部分承诺值为1
        message_commitment = 1
        # 将所有分块的承诺值累乘
        for res in partial_results:
            message_commitment = (message_commitment * res) % JanusCore.MOD_P

        # 合并得到最终承诺值
        final_commitment = (message_commitment * h_term) % JanusCore.MOD_P

        # 返回最终的向量承诺值和致盲部分
        return final_commitment, h_term

    @staticmethod
    def _vector_commit_single(vector, r, scale, use_quantization, commitment_ratio=1.0):
        """
        单线程版本的向量承诺计算

        Args:
            vector (list): 待承诺的向量
            r (int): 致盲因子
            scale (int): 缩放因子
            use_quantization (bool): 是否启用量化
            commitment_ratio (float): 计算承诺的维度比例，范围[0, 1]，默认为1.0（全部维度）

        Returns:
            tuple: (final_commitment, blinder_term)
        """
        # 根据承诺比例确定实际参与承诺计算的向量部分
        if commitment_ratio < 1.0:
            # 计算需要承诺的元素数量
            commitment_size = max(1, int(len(vector) * commitment_ratio))
            # 取向量的前commitment_size个元素
            vector_to_commit = vector[:commitment_size]
        else:
            # 如果承诺比例为1.0或更大，使用整个向量
            vector_to_commit = vector
            
        # 初始化承诺值为1（乘法单位元）
        commitment = 1
        # 遍历向量中的每个元素
        for i, val in enumerate(vector_to_commit):
            # 根据是否启用量化决定如何处理数值
            if use_quantization:
                # 如果启用量化，则将浮点数乘以缩放因子转换为整数
                val_int = int(val * scale)
            else:
                # 如果不启用量化，则直接转换为整数
                val_int = int(val)
            # 对指数取模(MOD_P-1)，这是由于费马小定理的要求
            exp = val_int % (JanusCore.MOD_P - 1)
            # 获取对应索引的生成元
            g_i = JanusCore.get_generator(i)
            # 计算g_i^{exp} mod MOD_P
            term = pow(g_i, exp, JanusCore.MOD_P)
            # 累乘到承诺值中
            commitment = (commitment * term) % JanusCore.MOD_P

        # 计算h^r mod P部分
        # 对指数r取模(MOD_P - 1)
        r_exp = r % (JanusCore.MOD_P - 1)
        # 计算H_BASE的r_exp次幂模MOD_P的结果
        h_term = pow(JanusCore.H_BASE, r_exp, JanusCore.MOD_P)
        # 合并得到最终承诺值
        final_commitment = (commitment * h_term) % JanusCore.MOD_P
        # 返回承诺值
        return final_commitment, h_term

    @staticmethod
    def shc_verify(C_total_agg, C_r_agg, vector_agg, scale=100000, use_quantization=True, commitment_ratio=1.0):
        """
        SHC (Separable Homomorphic Commitment) 验证

        原理:
        C_m = C_total_agg / C_r_agg  (即 C_total_agg * C_r_agg^{-1} mod P)
        验证 C_m == Commit(vector_agg, 0)

        Args:
            C_total_agg (int): S1聚合的完整承诺值
            C_r_agg (int): S0聚合的致盲部分承诺值
            vector_agg (list): 聚合向量
            scale (int): 缩放因子
            use_quantization (bool): 是否启用量化
            commitment_ratio (float): 计算承诺的维度比例，范围[0, 1]，默认为1.0（全部维度）

        Returns:
            bool: 验证结果
        """
        try:
            # 1. 分离承诺 (Se 算法)
            # 计算 C_r_agg 的模逆元
            C_r_inv = JanusCore.mod_inverse(C_r_agg, JanusCore.MOD_P)
            # 计算消息部分的承诺值 C_m
            C_m = (C_total_agg * C_r_inv) % JanusCore.MOD_P

            # 2. 计算期望的承诺值 (PCommit 算法)
            # 这里 r=0，因为我们只计算消息部分 g^x
            expected_C_m, _ = JanusCore.vector_commit(vector_agg, 0, scale, use_quantization, commitment_ratio)

            # 3. 比较
            # 在密码学协议中，承诺的验证应当是精确的
            is_equal = C_m == expected_C_m
            
            # 如果严格相等失败，输出调试信息
            if not is_equal:
                print(f"[DEBUG] SHC验证失败详情:")
                print(f"[DEBUG] C_total_agg: {C_total_agg}")
                print(f"[DEBUG] C_r_agg: {C_r_agg}")
                print(f"[DEBUG] C_r_inv: {C_r_inv}")
                print(f"[DEBUG] C_m (分离后): {C_m}")
                print(f"[DEBUG] expected_C_m (计算): {expected_C_m}")
                print(f"[DEBUG] vector_agg length: {len(vector_agg) if vector_agg else 0}")
                print(f"[DEBUG] 差值: {abs(C_m - expected_C_m) if isinstance(C_m, int) and isinstance(expected_C_m, int) else 'N/A'}")
            
            return is_equal
        except Exception as e:
            print(f"[ERROR] SHC验证过程中发生异常: {e}")
            return False

    # --- ElGamal 公钥加密系统 ---
    @staticmethod
    def keygen():
        """
        生成ElGamal密钥对
        
        Returns:
            tuple: (sk, pk) 私钥和公钥
                - sk (int): 私钥，范围在[2, MOD_P-2]
                - pk (int): 公钥，pk = G_BASE^sk mod MOD_P
        """
        # 使用安全的ElGamal实现
        return SecureElGamal.keygen()

    @staticmethod
    def encrypt(pk, message_int):
        """
        ElGamal加密算法
        
        Args:
            pk (int): 公钥
            message_int (int): 待加密的整数消息
            
        Returns:
            tuple: (c1, c2) 密文对
                - c1 (int): c1 = G_BASE^y mod MOD_P
                - c2 (int): c2 = message * pk^y mod MOD_P
        """
        # 使用安全的ElGamal实现
        return SecureElGamal.encrypt(pk, message_int)

    @staticmethod
    def decrypt(sk, ciphertext):
        """
        ElGamal解密算法
        
        Args:
            sk (int): 私钥
            ciphertext (tuple): 密文对(c1, c2)
            
        Returns:
            int: 解密后的消息
        """
        # 使用安全的ElGamal实现
        return SecureElGamal.decrypt(sk, ciphertext)

    @staticmethod
    def prg(seed, length):
        """
        浮点数伪随机数生成器（旧版兼容）
        
        Args:
            seed (int): 随机种子
            length (int): 生成随机数的个数
            
        Returns:
            list: 长度为length的高斯分布随机数列表
        """
        # 使用安全的PRG实现
        float_seq = SecurePRG.generate_float_sequence(seed, length)
        # 为了近似正态分布，使用中心极限定理
        result = []
        for i in range(length):
            # 取12个[0,1)的均匀分布随机数，相加并减去6得到近似正态分布
            sum_uniform = sum(SecurePRG.generate_float_sequence(seed + i * 1000, 12)) - 6
            result.append(sum_uniform)
        return result

    @staticmethod
    def prg_int(seed, length, range_limit=1000000):
        """
        整数伪随机数生成器
        
        Args:
            seed (int): 随机种子
            length (int): 生成随机数的个数
            range_limit (int): 随机数范围限制，默认为1000000
            
        Returns:
            list: 长度为length的整数随机数列表，范围在[-range_limit, range_limit]
        """
        # 使用安全的PRG实现
        result = []
        for i in range(length):
            # 生成[0, 2*range_limit]范围内的随机整数，然后映射到[-range_limit, range_limit]
            rand_int = SecurePRG.generate_int_sequence(seed + i, 1, 0, 2 * range_limit)[0]
            mapped_int = rand_int - range_limit
            result.append(mapped_int)
        return result

    @staticmethod
    def add_vectors(v1, v2):
        """
        向量加法运算
        
        Args:
            v1 (list): 第一个向量
            v2 (list): 第二个向量
            
        Returns:
            list: 两个向量的和
        """
        # 对应位置元素相加，使用zip函数将两个向量配对
        return [a + b for a, b in zip(v1, v2)]

    @staticmethod
    def subtract_vectors(v1, v2):
        """
        向量减法运算
        
        Args:
            v1 (list): 被减向量
            v2 (list): 减向量
            
        Returns:
            list: 两个向量的差
        """
        # 对应位置元素相减，使用zip函数将两个向量配对
        return [a - b for a, b in zip(v1, v2)]