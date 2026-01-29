"""
Janus协议服务器端模块 (重构版)

该模块实现了Janus协议中的双服务器架构，移除了死代码，并将功能拆分为独立方法以便于性能测试。
1. 主服务器MainServer (S0): 负责聚合掩码更新向量、聚合承诺致盲部分(Cr)、更新全局模型。
2. 助手服务器AssistantServer (S1): 负责解密用户掩码种子、聚合掩码、聚合完整承诺(C)。
"""

# 导入copy模块，用于深度复制对象
import copy
# 导入torch模块，用于处理神经网络相关操作
import torch
# 从utils包导入janus_core模块，使用其中的密码学原语
from utils.janus_core import JanusCore
# 导入性能统计模块
from utils.performance_tracker import PerformanceTracker, OperationTimer
# 导入datetime模块，用于记录日志时间
import datetime
# 导入time模块，用于测量执行时间
import time

class AssistantServer:
    """
    助手服务器(S1)类

    主要职责：
    1. decrypt_secrets: 解密客户端上传的种子
    2. aggregate_masks: 基于解密的种子，生成并聚合掩码向量 (SK_t)
    3. aggregate_commitments: 聚合完整承诺 (Prod(C))
    """

    def __init__(self, sk):
        """
        初始化助手服务器实例

        Args:
            sk (int): S1的私钥，用于解密客户端发送的加密数据
        """
        # 存储S1的私钥
        self.sk = sk
        # 缓存本轮解密后的种子数据，供后续聚合使用
        self.decrypted_seeds = []
        
        # 初始化性能统计变量
        self.total_decrypt_time = 0.0
        self.total_agg_masks_time = 0.0
        self.total_agg_commitments_time = 0.0
        self.round_count = 0
        
        # 初始化性能统计跟踪器
        self.performance_tracker = PerformanceTracker()

    def decrypt_secrets(self, encrypted_secrets_list):
        """
        [性能测试点] 解密阶段
        接收加密列表，解密并存储到内部状态。

        Args:
            encrypted_secrets_list (list): 包含 {'enc_seed':...} 的列表
        """
        # 记录解密开始时间
        start_time = time.time()
        
        # 清空上一轮解密的状态数据
        self.decrypted_seeds = []

        # 遍历所有客户端发送的加密秘密信息
        for secrets in encrypted_secrets_list:
            # 提取加密的种子
            enc_seed = secrets['enc_seed']

            # 使用S1的私钥解密种子
            seed = JanusCore.decrypt(self.sk, enc_seed)

            # 将解密后的种子添加到缓存列表中
            self.decrypted_seeds.append(seed)
        
        # 记录解密结束时间
        end_time = time.time()
        # 计算解密耗时
        decrypt_time = end_time - start_time
        
        # 使用性能跟踪器记录解密时间
        self.performance_tracker.record_s1_operation('total_decrypt_time', decrypt_time)
        # 同时更新本地统计变量以保持向后兼容
        self.total_decrypt_time += decrypt_time
        
        # 打印掩码密文解密耗时日志
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [S1] 掩码密文解密耗时: {decrypt_time*1000:.4f}毫秒")

    def aggregate_masks(self, vec_len):
        """
        [性能测试点] 掩码生成与聚合阶段
        计算 Sum(PRG(seed))

        Args:
            vec_len (int): 模型参数向量长度

        Returns:
            list: 聚合后的掩码向量 (整数列表)
        """
        # 记录掩码聚合开始时间
        start_time = time.time()
        
        # 如果没有解密后的种子数据，则返回全零向量
        if not self.decrypted_seeds:
            return [0] * vec_len

        # 初始化聚合向量为全零向量
        total_mask = [0] * vec_len

        # 遍历所有解密后的种子
        for seed in self.decrypted_seeds:
            # 使用种子生成伪随机数向量作为掩码
            mask = JanusCore.prg_int(seed, vec_len)
            # 将当前掩码向量累加到总掩码向量中
            total_mask = JanusCore.add_vectors(total_mask, mask)
        
        # 记录掩码聚合结束时间
        end_time = time.time()
        # 计算聚合耗时
        agg_time = end_time - start_time
        
        # 使用性能跟踪器记录掩码聚合时间
        self.performance_tracker.record_s1_operation('total_agg_masks_time', agg_time)
        # 同时更新本地统计变量以保持向后兼容
        self.total_agg_masks_time += agg_time
        
        # 打印解密后的掩码明文聚合耗时日志
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [S1] 解密后的掩码明文聚合耗时: {agg_time*1000:.4f}毫秒")

        # 返回聚合后的掩码向量
        return total_mask

    def aggregate_commitments(self, commitments_list):
        """
        [性能测试点] 完整承诺聚合阶段 (S1)
        利用同态性质计算 Prod(C_i) mod P

        Args:
            commitments_list (list): 客户端上传的完整承诺值(int)列表

        Returns:
            int: S1聚合的完整承诺 C_total
        """
        # 记录承诺聚合开始时间
        start_time = time.time()
        
        # 初始化全局承诺值为1（乘法单位元）
        total_commitment = 1
        
        # 遍历所有客户端上传的承诺值
        for c in commitments_list:
            # 将当前承诺值累乘到全局承诺值中，并对MOD_P取模
            total_commitment = (total_commitment * c) % JanusCore.MOD_P
        
        # 记录承诺聚合结束时间
        end_time = time.time()
        # 计算聚合耗时
        agg_time = end_time - start_time
        
        # 使用性能跟踪器记录承诺聚合时间
        self.performance_tracker.record_s1_operation('total_agg_commitments_time', agg_time)
        # 同时更新本地统计变量以保持向后兼容
        self.total_agg_commitments_time += agg_time
        
        # 打印完整承诺聚合耗时日志
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [S1] 完整承诺聚合耗时: {agg_time*1000:.4f}毫秒")

        # 返回全局聚合承诺
        return total_commitment
    
    def increment_round(self):
        """
        增加轮次计数
        """
        self.round_count += 1


class MainServer:
    """
    主服务器(S0)类

    主要职责：
    1. aggregate_masked_updates: 聚合客户端的掩码模型更新 (Sum(Y))
    2. aggregate_commitments: 聚合客户端的承诺致盲部分 (Prod(Cr))
    3. update_global_model: 将最终计算出的平均权重应用到PyTorch模型
    """

    def __init__(self, args):
        """
        初始化主服务器实例

        Args:
            args (Namespace): 包含配置参数的命名空间对象
        """
        # 存储配置参数
        self.args = args
        # 定义定点化系数：将浮点数映射到整数，用于提高计算精度
        self.scale_factor = 100000
        
        # 初始化性能统计变量
        self.total_agg_masked_updates_time = 0.0
        self.total_agg_commitments_time = 0.0
        self.round_count = 0
        
        # 初始化性能统计跟踪器
        self.performance_tracker = PerformanceTracker()

    def aggregate_masked_updates(self, masked_updates_list):
        """
        [性能测试点] 模型更新聚合阶段
        计算 Sum(\\hat{x}_i)

        Args:
            masked_updates_list (list): 客户端上传的掩码向量列表

        Returns:
            list: 聚合后的掩码向量
        """
        # 记录掩码聚合开始时间
        start_time = time.time()
        
        # 如果没有掩码更新向量，则返回空列表
        if not masked_updates_list:
            return []

        # 获取向量长度
        vec_len = len(masked_updates_list[0])
        # 初始化聚合向量为全零向量
        agg_masked_update = [0] * vec_len

        # 遍历所有客户端上传的掩码更新向量
        for vec in masked_updates_list:
            # 将当前向量累加到聚合向量中
            agg_masked_update = JanusCore.add_vectors(agg_masked_update, vec)
        
        # 记录掩码聚合结束时间
        end_time = time.time()
        # 计算聚合耗时
        agg_time = end_time - start_time
        
        # 使用性能跟踪器记录掩码聚合时间
        self.performance_tracker.record_s0_operation('total_agg_masked_updates_time', agg_time)
        # 同时更新本地统计变量以保持向后兼容
        self.total_agg_masked_updates_time += agg_time
        
        # 打印掩码梯度聚合耗时日志
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [S0] 掩码梯度聚合耗时: {agg_time*1000:.4f}毫秒")

        # 返回聚合后的掩码向量
        return agg_masked_update

    def aggregate_commitments(self, commitments_list):
        """
        [性能测试点] 承诺致盲部分聚合阶段 (S0)
        利用同态性质计算 Prod(C_{i,r}) mod P

        Args:
            commitments_list (list): 客户端上传的承诺致盲部分(int)列表

        Returns:
            int: 全局聚合承诺致盲部分 C_r_agg
        """
        # 记录承诺聚合开始时间
        start_time = time.time()
        
        # 初始化全局承诺值为1（乘法单位元）
        global_commitment = 1
        
        # 遍历所有客户端上传的承诺值
        for c in commitments_list:
            # 将当前承诺值累乘到全局承诺值中，并对MOD_P取模
            global_commitment = (global_commitment * c) % JanusCore.MOD_P
        
        # 记录承诺聚合结束时间
        end_time = time.time()
        # 计算聚合耗时
        agg_time = end_time - start_time
        
        # 使用性能跟踪器记录承诺聚合时间
        self.performance_tracker.record_s0_operation('total_agg_commitments_time', agg_time)
        # 同时更新本地统计变量以保持向后兼容
        self.total_agg_commitments_time += agg_time
        
        # 打印承诺致盲部分聚合耗时日志
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [S0] 承诺致盲部分聚合耗时: {agg_time*1000:.4f}毫秒")

        # 返回全局聚合承诺
        return global_commitment

    def update_global_model(self, final_weights_int, base_net, num_clients):
        """
        [性能测试点] 模型参数更新阶段
        将整数类型的聚合权重转换为浮点数，并加载到PyTorch模型中。

        Args:
            final_weights_int (list): 已经去掩码并求和的权重向量 (Sum(x))
            base_net (nn.Module): 待更新的全局模型
            num_clients (int): 参与聚合的客户端数量 (用于计算平均值)

        Returns:
            nn.Module: 更新后的模型
        """
        # 如果参与聚合的客户端数量为0，则直接返回原模型
        if num_clients == 0:
            return base_net

        # 1. 计算平均值并反定点化 (int -> float)
        # Formula: Avg = Sum / (N * Scale)
        # 将整数权重转换为浮点数权重，通过除以客户端数量和缩放因子
        avg_weights_float = [val / (num_clients * self.scale_factor) for val in final_weights_int]

        # 2. 加载回 PyTorch 模型
        # 获取模型的当前状态字典
        net_state = base_net.state_dict()
        # 深度复制模型状态字典
        new_state = copy.deepcopy(net_state)
        # 初始化索引计数器
        idx = 0

        # 遍历模型状态字典中的每一层
        for key in net_state:
            # 获取当前层的形状
            shape = net_state[key].shape
            # 获取当前层参数的数量
            numel = net_state[key].numel()

            # 切片并重塑
            # 从平均权重浮点数列表中切片出当前层对应的参数
            layer_data = avg_weights_float[idx: idx + numel]
            # 将参数转换为tensor并调整形状，然后更新到新状态字典中
            new_state[key] = torch.tensor(layer_data).view(shape)
            # 更新索引计数器
            idx += numel

        # 将新状态字典加载到基础模型中
        base_net.load_state_dict(new_state)
        # 返回更新后的模型
        return base_net
    
    def increment_round(self):
        """
        增加轮次计数
        """
        self.round_count += 1
