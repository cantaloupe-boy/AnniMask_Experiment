"""
Janus协议客户端模块

该模块实现了Janus协议中的客户端逻辑，包括：
1. 数据集分割处理
2. 本地模型训练
3. 向量承诺计算
4. 数据加密和掩码处理
"""

# 导入torch模块，用于构建和训练神经网络
import torch
# 从torch模块导入nn子模块，用于定义神经网络层
from torch import nn
# 从torch.utils.data导入DataLoader和Dataset，用于数据加载和处理
from torch.utils.data import DataLoader, Dataset
# 从utils包导入janus_core模块，使用其中的密码学原语
from utils.janus_core import JanusCore
# 导入copy模块，用于深度复制对象
import copy


# 导入time模块，用于测量执行时间
import time
# 导入datetime模块，用于记录日志时间
import datetime
# 导入secrets模块，用于生成安全的随机数
import secrets
# 导入pickle模块，用于序列化数据以计算传输大小
import pickle
# 导入sys模块，用于获取对象大小
import sys
# 导入性能统计模块
from utils.performance_tracker import PerformanceTracker, OperationTimer
# 导入通信统计模块
from utils.comm_stats import GlobalCommunicationManager


class DatasetSplit(Dataset):
    """
    数据集分割类
    
    该类用于将原始数据集按照指定索引进行分割，以便不同客户端拥有不同的数据子集。
    """

    def __init__(self, dataset, idxs):
        """
        初始化数据集分割对象
        
        Args:
            dataset (Dataset): 原始数据集
            idxs (list): 用于分割的索引列表
        """
        # 存储原始数据集
        self.dataset = dataset
        # 将索引列表转换为list类型并存储
        self.idxs = list(idxs)

    def __len__(self):
        """
        获取分割后数据集的长度
        
        Returns:
            int: 数据集大小
        """
        # 返回索引列表的长度
        return len(self.idxs)

    def __getitem__(self, item):
        """
        获取指定索引的数据项
        
        Args:
            item (int): 数据项索引
            
        Returns:
            tuple: (image, label) 图像和标签元组
        """
        # 根据索引获取数据项
        image, label = self.dataset[self.idxs[item]]
        # 返回图像和标签
        return image, label


class JanusClient:
    """
    Janus协议客户端类
    
    该类实现了Janus协议中客户端的功能，包括：
    1. 本地模型训练
    2. 参数量化和掩码处理
    3. 向量承诺计算
    4. 数据加密
    5. 最终模型验证
    """

    def __init__(self, args, dataset, idxs, s1_pk, client_index=None):
        """
        初始化Janus客户端
        
        Args:
            args (Namespace): 配置参数
            dataset (Dataset): 客户端使用的数据集
            idxs (list): 数据索引列表
            s1_pk (int): 助手服务器S1的公钥
            client_index (int, optional): 客户端索引编号，用于生成顺序标识符
        """
        # 存储配置参数
        self.args = args
        # 存储数据集
        self.dataset = dataset
        # 存储数据索引
        self.idxs = idxs
        # 创建数据加载器，用于批量处理数据，batch_size由args.local_bs指定，打乱数据顺序
        self.trainloader = DataLoader(DatasetSplit(dataset, idxs), batch_size=self.args.local_bs, shuffle=True)
        # 存储助手服务器S1的公钥，用于加密
        self.s1_pk = s1_pk
        # 生成客户端唯一标识符
        if client_index is not None:
            # 如果提供了客户端索引，则生成格式化的客户端ID
            self.client_id = f"Client_{client_index:03d}"
        else:
            # 如果没有提供客户端索引，则使用第一个数据索引生成客户端ID
            self.client_id = f"User_{list(idxs)[0]}"
        # 定义损失函数为交叉熵损失
        self.criterion = nn.CrossEntropyLoss()
        # 添加客户端掉线标记，默认为False
        self.dropped_out = False
        # 客户端是否被选中掉线，默认为False
        self.selected_for_dropout = False

        # 定义定点化系数：将浮点数映射到整数，用于提高计算精度
        self.scale_factor = 100000
        
        # 存储承诺比例参数
        if hasattr(args, 'commitment_ratio'):
            self.commitment_ratio = args.commitment_ratio
        else:
            self.commitment_ratio = 1.0
        
        # 初始化性能统计变量
        self.total_mask_grad_enc_time = 0.0  # 新增：用掩码对梯度进行加密的时间
        self.total_pk_mask_enc_time = 0.0  # 新增：对掩码进行公钥加密的时间
        self.total_commitment_time = 0.0
        self.total_verification_time = 0.0
        self.total_unmask_time = 0.0
        self.round_count = 0
        
        # 初始化通信开销统计变量
        self.masked_gradients_size = 0.0      # 梯度加掩码后的数据量大小（字节）
        self.encrypted_masks_size = 0.0      # 对掩码进行公钥加密后的数据量大小（字节）
        self.blind_commitments_size = 0.0    # 致盲部分承诺的数据量大小（字节）
        self.full_commitments_size = 0.0     # 完整承诺的数据量大小（字节）
        
        # 从服务器接收的数据量统计变量
        self.aggregated_masked_gradients_size = 0.0  # 从服务器S0接收的聚合后的梯度总和的数据量大小（字节）
        self.aggregated_blind_commitments_size = 0.0 # 从服务器S0接收的聚合后的致盲部分承诺的数据量大小（字节）
        self.aggregated_masks_size = 0.0             # 从服务器S1接收的聚合后的掩码总和的数据量大小（字节）
        self.aggregated_full_commitments_size = 0.0  # 从服务器S1接收的完整承诺的数据量大小（字节）
        
        # 初始化性能统计跟踪器
        self.performance_tracker = PerformanceTracker()
        
        # 初始化通信统计管理器
        self.comm_manager = GlobalCommunicationManager()

    def train_and_commit(self, net, client_idx=None, total_clients=None):
        """
        本地训练并生成承诺
        
        Args:
            net (nn.Module): 本地神经网络模型
            client_idx (int, optional): 当前客户端索引（用于进度显示）
            total_clients (int, optional): 总客户端数量（用于进度显示）
            
        Returns:
            tuple: (weights, payload) 模型权重和载荷数据
                - weights (dict): 模型权重
                - payload (dict): 包含掩码更新、承诺和加密秘密的载荷
        """
        # 设置模型为训练模式
        net.train()
        # 初始化优化器，使用SGD优化算法，学习率由args.lr指定，动量由args.momentum指定
        optimizer = torch.optim.SGD(net.parameters(), lr=self.args.lr, momentum=self.args.momentum)

        # 进行本地训练，训练轮数由local_ep参数指定
        # 初始化总批次数计数器
        total_batch_count = 0
        # 进行多轮本地训练
        for iter in range(self.args.local_ep):
            # 初始化当前轮次的批次数计数器
            batch_count = 0
            # 遍历训练数据加载器中的每个批次
            for batch_idx, (images, labels) in enumerate(self.trainloader):
                # 将图像和标签数据移到指定设备上（GPU或CPU）
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                # 清零梯度
                net.zero_grad()
                # 前向传播，计算预测概率
                log_probs = net(images)
                # 计算损失
                loss = self.criterion(log_probs, labels)
                # 反向传播
                loss.backward()
                # 更新模型参数
                optimizer.step()
                # 增加当前轮次的批次数
                batch_count += 1
            # 将当前轮次的批次数累加到总批次数中
            total_batch_count += batch_count
        # 打印合并后的训练完成信息
        if client_idx is not None and total_clients is not None:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] [进度: {client_idx}/{total_clients}] 本地训练完成，共 {self.args.local_ep} 轮，总计 {total_batch_count} 个批次")
        else:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] 本地训练完成，共 {self.args.local_ep} 轮，总计 {total_batch_count} 个批次")

        # 1. 提取模型参数
        # 获取模型的状态字典（包含所有参数）
        weights = net.state_dict()
        # 将参数展平为一维列表
        flat_weights = []
        # 遍历模型的所有参数键
        for key in weights:
            # 将每个参数张量展平并转换为列表，然后扩展到flat_weights中
            flat_weights.extend(weights[key].cpu().view(-1).tolist())

        # 精简参数提取日志

        # 2. 参数定点化 (Quantization) 并添加参数裁剪以避免数值过大
        # 将浮点数参数转换为整数，以保证后续计算的精确性
        # 添加参数裁剪以避免数值过大导致的计算复杂度问题
        # 使用更宽松的裁剪范围，避免过度限制影响模型学习能力
        clipped_flat_weights = [max(min(w, 1000.0), -1000.0) for w in flat_weights]  # 限制权重范围到[-1000, 1000]
        weights_int = [int(w * self.scale_factor) for w in clipped_flat_weights]

        # 3. 生成安全随机数
        # 生成用于掩码的种子，使用更安全的随机数生成
        seed_int = secrets.randbelow(1 << 64)  # 生成0到2^64-1之间的随机数
        # 生成用于承诺的致盲因子，使用更安全的随机数生成
        r_int = secrets.randbelow(JanusCore.MOD_P)  # 生成0到MOD_P-1之间的随机数

        # 精简随机数生成日志

        # 4. 整数掩码处理
        # 使用整数伪随机数生成器生成整数掩码
        mask_vec_int = JanusCore.prg_int(seed_int, len(weights_int))
        
        # 记录用掩码对梯度进行加密开始时间
        start_mask_grad_enc = time.time()
        # 在整数域进行向量加法，保证绝对精确，无精度损失
        masked_update_int = JanusCore.add_vectors(weights_int, mask_vec_int)
        # 记录用掩码对梯度进行加密结束时间
        end_mask_grad_enc = time.time()
        # 计算用掩码对梯度进行加密耗时
        mask_grad_enc_time = end_mask_grad_enc - start_mask_grad_enc

        # 使用性能跟踪器记录梯度加密时间
        self.performance_tracker.record_client_operation('total_mask_grad_enc_time', mask_grad_enc_time)
        # 同时更新本地统计变量以保持向后兼容
        self.total_mask_grad_enc_time += mask_grad_enc_time
        
        # 输出用掩码对梯度进行加密耗时日志
        if client_idx is not None and total_clients is not None:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] [进度: {client_idx}/{total_clients}] 用掩码对梯度进行加密耗时: {mask_grad_enc_time*1000:.4f}毫秒")
        else:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] 用掩码对梯度进行加密耗时: {mask_grad_enc_time*1000:.4f}毫秒")

        # 5. 计算向量承诺
        # 记录开始时间
        start_t = time.time()
        # 计算向量承诺，返回(完整承诺, 致盲部分)
        commitment_C, commitment_r = JanusCore.vector_commit(weights_int, r_int, use_quantization=False, commitment_ratio=self.commitment_ratio)
        # 记录结束时间
        end_t = time.time()
        # 计算承诺计算耗时
        commitment_time = end_t - start_t
        
        # 使用性能跟踪器记录承诺计算时间
        self.performance_tracker.record_client_operation('total_commitment_time', commitment_time)
        # 同时更新本地统计变量以保持向后兼容
        self.total_commitment_time += commitment_time
        
        # 获取当前时间戳
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # 打印向量承诺计算完成日志
        if client_idx is not None and total_clients is not None:
            print(f"[{timestamp}] [{self.client_id}] [进度: {client_idx}/{total_clients}] 向量承诺计算完成，耗时 {commitment_time*1000:.2f}毫秒")
        else:
            print(f"[{timestamp}] [{self.client_id}] 向量承诺计算完成，耗时 {commitment_time*1000:.2f}毫秒")

        # 6. 对掩码进行公钥加密
        # 记录对掩码进行公钥加密开始时间
        start_enc = time.time()
        
        # 使用助手服务器S1的公钥加密种子 (用于掩码恢复)
        enc_seed = JanusCore.encrypt(self.s1_pk, seed_int)
        # 记录对掩码进行公钥加密结束时间
        end_enc = time.time()
        # 计算加密耗时
        enc_time = end_enc - start_enc
        
        # 使用性能跟踪器记录公钥加密时间
        self.performance_tracker.record_client_operation('total_pk_mask_enc_time', enc_time)
        # 同时更新本地统计变量以保持向后兼容
        self.total_pk_mask_enc_time += enc_time
        
        # 注: 根据论文协议，S1不再需要解密随机数r，而是直接聚合完整承诺C
        # 因此此处虽然可以加密r，但S1端将不再处理
        
        # 输出对掩码进行公钥加密加密耗时日志
        if client_idx is not None and total_clients is not None:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] [进度: {client_idx}/{total_clients}] 对掩码进行公钥加密耗时: {enc_time*1000:.4f}毫秒")
        else:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] 对掩码进行公钥加密耗时: {enc_time*1000:.4f}毫秒")
        
        # 增加轮次计数
        self.round_count += 1


        # 计算通信数据量
        # 梯度加掩码后的数据量（字节）
        import sys
        import pickle
        masked_gradients_size = sys.getsizeof(pickle.dumps(masked_update_int))
        # 对掩码进行公钥加密后的数据量（字节）
        encrypted_masks_size = sys.getsizeof(pickle.dumps(enc_seed))
        # 致盲部分承诺的数据量（字节）
        blind_commitments_size = sys.getsizeof(pickle.dumps(commitment_r))
        # 完整承诺的数据量（字节）
        full_commitments_size = sys.getsizeof(pickle.dumps(commitment_C))
        
        # 记录通信数据量到统计器
        self.comm_manager.comm_stats.record_client_communication('masked_gradients_size', masked_gradients_size)
        self.comm_manager.comm_stats.record_client_communication('encrypted_masks_size', encrypted_masks_size)
        self.comm_manager.comm_stats.record_client_communication('blind_commitments_size', blind_commitments_size)
        self.comm_manager.comm_stats.record_client_communication('full_commitments_size', full_commitments_size)
        
        # 更新本地统计变量
        self.masked_gradients_size = masked_gradients_size
        self.encrypted_masks_size = encrypted_masks_size
        self.blind_commitments_size = blind_commitments_size
        self.full_commitments_size = full_commitments_size
        
        # 构造载荷数据
        # 根据协议:
        # 发送给 S0: (masked_update, commitment_r)
        # 发送给 S1: (encrypted_seed, commitment_full)
        payload = {
            'client_id': self.client_id,           # 客户端标识符
            'masked_update': masked_update_int,    # 掩码后的参数更新（整数向量）
            'commitment_full': commitment_C,       # 完整向量承诺值 (C = g^x * h^r)
            'commitment_r': commitment_r,          # 承诺的致盲部分 (C_r = h^r)
            'encrypted_secrets': {'enc_seed': enc_seed}  # 加密的秘密信息 (仅需种子)
        }

        # 打印本地训练及承诺生成完毕日志
        if client_idx is not None and total_clients is not None:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] [进度: {client_idx}/{total_clients}] 本地训练及承诺生成完毕，准备上传载荷")
        else:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] 本地训练及承诺生成完毕，准备上传载荷")
        # 返回模型权重和载荷数据
        return net.state_dict(), payload

    def verify_final_model(self, global_sum_weights_int, s0_agg_update_vec, s1_agg_mask_vec, s0_cr_agg, s1_c_agg, client_idx=None, total_clients=None):
        """
        验证最终聚合模型的完整性 (SHC 分离验证)

        Args:
            global_sum_weights_int (list): 全局聚合权重向量
            s0_cr_agg (int): S0聚合的致盲承诺部分 (C_r_agg)
            s1_c_agg (int): S1聚合的完整承诺 (C_total_agg)
            client_idx (int, optional): 当前客户端索引（用于进度显示）
            total_clients (int, optional): 总客户端数量（用于进度显示）

        Returns:
            bool: 验证结果，True表示验证通过，False表示验证失败
        """
        # 获取当前时间戳
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # 打印正在验证聚合模型的日志
        if client_idx is not None and total_clients is not None:
            print(f"[{timestamp}] [{self.client_id}] [进度: {client_idx}/{total_clients}] 正在验证聚合模型的完整性...")
        else:
            print(f"[{timestamp}] [{self.client_id}] 正在验证聚合模型的完整性...")

        # 记录承诺验证开始时间
        start_verify = time.time()
        
        # 计算从服务器接收的数据量
        import sys
        import pickle
        # 从S0接收的聚合梯度数据量
        aggregated_masked_gradients_size = sys.getsizeof(pickle.dumps(s0_agg_update_vec))
        # 从S0接收的聚合致盲承诺数据量
        aggregated_blind_commitments_size = sys.getsizeof(pickle.dumps(s0_cr_agg))
        # 从S1接收的聚合完整承诺数据量
        aggregated_full_commitments_size = sys.getsizeof(pickle.dumps(s1_c_agg))
        # 从S1接收的聚合掩码数据量
        aggregated_masks_size = sys.getsizeof(pickle.dumps(s1_agg_mask_vec))
        
        # 记录从服务器接收的数据量到统计器
        self.comm_manager.comm_stats.record_server_communication('aggregated_masked_gradients_size', aggregated_masked_gradients_size)
        self.comm_manager.comm_stats.record_server_communication('aggregated_blind_commitments_size', aggregated_blind_commitments_size)
        self.comm_manager.comm_stats.record_server_communication('aggregated_full_commitments_size', aggregated_full_commitments_size)
        self.comm_manager.comm_stats.record_server_communication('aggregated_masks_size', aggregated_masks_size)
        
        # 更新本地统计变量
        self.aggregated_masked_gradients_size = aggregated_masked_gradients_size
        self.aggregated_blind_commitments_size = aggregated_blind_commitments_size
        self.aggregated_full_commitments_size = aggregated_full_commitments_size
        self.aggregated_masks_size = aggregated_masks_size
        
        # 执行去掩码操作
        import sys
        final_sum_weights_int = JanusCore.subtract_vectors(s0_agg_update_vec, s1_agg_mask_vec)
        
        # 验证聚合承诺 (使用 JanusCore.shc_verify)
        # 验证 C_total / C_r == Commit(X)
        if client_idx is not None and total_clients is not None:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] [进度: {client_idx}/{total_clients}] 开始验证 - 向量长度: {len(final_sum_weights_int) if final_sum_weights_int else 0}")
        else:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] 开始验证 - 向量长度: {len(final_sum_weights_int) if final_sum_weights_int else 0}")
        is_valid = JanusCore.shc_verify(
            C_total_agg=s1_c_agg,                 # S1 提供的完整承诺
            C_r_agg=s0_cr_agg,                    # S0 提供的致盲部分
            vector_agg=final_sum_weights_int,    # 计算出的聚合向量（去掩码后）
            use_quantization=False,               # 不使用量化，因为输入已经是整数
            commitment_ratio=self.commitment_ratio # 使用客户端的承诺比例
        )
        # 记录承诺验证结束时间
        end_verify = time.time()
        # 计算承诺验证耗时
        verify_time = end_verify - start_verify
        
        # 使用性能跟踪器记录承诺验证时间
        self.performance_tracker.record_client_operation('total_verification_time', verify_time)
        # 同时更新本地统计变量以保持向后兼容
        self.total_verification_time += verify_time
        
        # 输出承诺验证耗时日志
        if client_idx is not None and total_clients is not None:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] [进度: {client_idx}/{total_clients}] 承诺验证耗时: {verify_time*1000:.4f}毫秒")
        else:
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] 承诺验证耗时: {verify_time*1000:.4f}毫秒")
        
        # 如果验证通过
        if is_valid:
            # 打印模型验证成功日志
            if client_idx is not None and total_clients is not None:
                print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] [进度: {client_idx}/{total_clients}] 模型验证成功！聚合结果完整可信")
            else:
                print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] 模型验证成功！聚合结果完整可信")
        else:
            # 打印模型验证失败日志
            if client_idx is not None and total_clients is not None:
                print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] [进度: {client_idx}/{total_clients}] 模型验证失败！聚合结果可能被篡改")
            else:
                print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [{self.client_id}] 模型验证失败！聚合结果可能被篡改")
        # 返回验证结果
        return is_valid
    
    def add_unmask_time(self, unmask_time):
        """
        累加解掩码时间到统计变量
        
        Args:
            unmask_time (float): 解掩码操作耗时
        """
        # 使用性能跟踪器记录解掩码时间
        self.performance_tracker.record_client_operation('total_unmask_time', unmask_time)
        # 同时更新本地统计变量以保持向后兼容
        self.total_unmask_time += unmask_time