"""
性能统计跟踪模块
该模块负责跟踪和统计联邦学习系统中各组件的性能数据
"""

import time
import datetime
import os


class PerformanceTracker:
    """
    性能数据跟踪器
    用于收集、计算和输出性能统计数据
    """
    
    def __init__(self):
        # 客户端性能统计
        self.client_stats = {
            'total_mask_grad_enc_time': 0.0,  # 用掩码对梯度进行加密的总时间
            'total_pk_mask_enc_time': 0.0,   # 对掩码进行公钥加密的总时间
            'total_commitment_time': 0.0,    # 承诺计算总时间
            'total_verification_time': 0.0,  # 验证承诺总时间
            'total_unmask_time': 0.0,       # 解掩码总时间
        }
        
        # S0服务器性能统计
        self.s0_stats = {
            'total_agg_masked_updates_time': 0.0,  # 掩码梯度聚合总时间
            'total_agg_commitments_time': 0.0,     # 承诺致盲部分聚合总时间
        }
        
        # S1服务器性能统计
        self.s1_stats = {
            'total_decrypt_time': 0.0,             # 掩码密文解密总时间
            'total_agg_masks_time': 0.0,           # 解密后掩码聚合总时间
            'total_agg_commitments_time': 0.0,     # 完整承诺聚合总时间
        }
        
        # 训练相关统计
        self.total_rounds = 0
        self.total_selected_clients = 0
        self.total_trained_clients = 0

    def start_timer(self):
        """开始计时"""
        return time.time()
    
    def end_timer(self, start_time):
        """结束计时并返回耗时"""
        return time.time() - start_time

    def record_client_operation(self, operation_name, duration):
        """
        记录客户端操作耗时
        
        Args:
            operation_name (str): 操作名称
            duration (float): 操作耗时（秒）
        """
        if operation_name in self.client_stats:
            self.client_stats[operation_name] += duration

    def record_s0_operation(self, operation_name, duration):
        """
        记录S0服务器操作耗时
        
        Args:
            operation_name (str): 操作名称
            duration (float): 操作耗时（秒）
        """
        if operation_name in self.s0_stats:
            self.s0_stats[operation_name] += duration

    def record_s1_operation(self, operation_name, duration):
        """
        记录S1服务器操作耗时
        
        Args:
            operation_name (str): 操作名称
            duration (float): 操作耗时（秒）
        """
        if operation_name in self.s1_stats:
            self.s1_stats[operation_name] += duration

    def update_training_stats(self, rounds, selected_clients, trained_clients):
        """
        更新训练相关统计信息
        
        Args:
            rounds (int): 训练轮数
            selected_clients (int): 选中的客户端数量
            trained_clients (int): 实际训练的客户端数量
        """
        self.total_rounds = rounds
        self.total_selected_clients = selected_clients
        self.total_trained_clients = trained_clients

    def calculate_averages(self):
        """
        计算各项操作的平均耗时
        
        Returns:
            dict: 包含平均耗时的字典
        """
        avg_stats = {}
        
        # 计算客户端平均时间
        if self.total_selected_clients > 0:
            for key, value in self.client_stats.items():
                avg_stats[f'avg_{key}'] = value / self.total_selected_clients
        else:
            for key in self.client_stats.keys():
                avg_stats[f'avg_{key}'] = 0.0
        
        # 计算S0服务器平均时间
        if self.total_rounds > 0:
            for key, value in self.s0_stats.items():
                avg_stats[f'avg_{key}'] = value / self.total_rounds if self.total_rounds > 0 else 0.0
        else:
            for key in self.s0_stats.keys():
                avg_stats[f'avg_{key}'] = 0.0
        
        # 计算S1服务器平均时间
        if self.total_rounds > 0:
            for key, value in self.s1_stats.items():
                avg_stats[f'avg_{key}'] = value / self.total_rounds if self.total_rounds > 0 else 0.0
        else:
            for key in self.s1_stats.keys():
                avg_stats[f'avg_{key}'] = 0.0
        
        return avg_stats

    def print_performance_stats(self, include_communication_stats=True):
        """
        打印格式化的性能统计信息并保存到文件
        
        Args:
            include_communication_stats (bool): 是否包含通信开销统计
        """
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        avg_stats = self.calculate_averages()
        
        output_lines = []
        output_lines.append(f"\n[{timestamp}] === 计算开销统计 ===")
        
        output_lines.append("1. 客户端计算开销:")
        output_lines.append(f"  用掩码对梯度进行加密 - 总计算时间: {self.client_stats['total_mask_grad_enc_time']*1000:.2f} 毫秒")
        output_lines.append(f"           平均计算时间: {avg_stats['avg_total_mask_grad_enc_time']*1000:.2f} 毫秒")
        output_lines.append(f"  对掩码进行公钥加密 - 总计算时间: {self.client_stats['total_pk_mask_enc_time']*1000:.2f} 毫秒")
        output_lines.append(f"           平均计算时间: {avg_stats['avg_total_pk_mask_enc_time']*1000:.2f} 毫秒")
        output_lines.append(f"  承诺计算 - 总计算时间: {self.client_stats['total_commitment_time']*1000:.2f} 毫秒")
        output_lines.append(f"           平均计算时间: {avg_stats['avg_total_commitment_time']*1000:.2f} 毫秒")
        output_lines.append(f"  解掩码 - 总计算时间: {self.client_stats['total_unmask_time']*1000:.2f} 毫秒")
        output_lines.append(f"         平均计算时间: {avg_stats['avg_total_unmask_time']*1000:.2f} 毫秒")
        output_lines.append(f"  验证承诺 - 总计算时间: {self.client_stats['total_verification_time']*1000:.2f} 毫秒")
        output_lines.append(f"           平均计算时间: {avg_stats['avg_total_verification_time']*1000:.2f} 毫秒")
        
        output_lines.append(f"\n2. 服务器S0计算开销:")
        output_lines.append(f"  掩码梯度聚合 - 总计算时间: {self.s0_stats['total_agg_masked_updates_time']*1000:.2f} 毫秒")
        output_lines.append(f"              平均计算时间: {avg_stats['avg_total_agg_masked_updates_time']*1000:.2f} 毫秒")
        output_lines.append(f"  承诺致盲部分聚合 - 总计算时间: {self.s0_stats['total_agg_commitments_time']*1000:.2f} 毫秒")
        output_lines.append(f"                平均计算时间: {avg_stats['avg_total_agg_commitments_time']*1000:.2f} 毫秒")
        
        output_lines.append(f"\n3. 服务器S1计算开销:")
        output_lines.append(f"  掩码密文解密 - 总计算时间: {self.s1_stats['total_decrypt_time']*1000:.2f} 毫秒")
        output_lines.append(f"              平均计算时间: {avg_stats['avg_total_decrypt_time']*1000:.2f} 毫秒")
        output_lines.append(f"  解密后掩码聚合 - 总计算时间: {self.s1_stats['total_agg_masks_time']*1000:.2f} 毫秒")
        output_lines.append(f"                平均计算时间: {avg_stats['avg_total_agg_masks_time']*1000:.2f} 毫秒")
        output_lines.append(f"  完整承诺聚合 - 总计算时间: {self.s1_stats['total_agg_commitments_time']*1000:.2f} 毫秒")
        output_lines.append(f"              平均计算时间: {avg_stats['avg_total_agg_commitments_time']*1000:.2f} 毫秒")
        
        if include_communication_stats:
            output_lines.append(f"\n4. 通信开销统计:")
            
            # 从通信管理器获取统计信息
            try:
                from utils.comm_stats import GlobalCommunicationManager
                comm_manager = GlobalCommunicationManager()
                comm_stats = comm_manager.comm_stats
                
                # 输出通信开销信息
                output_lines.append(f"  客户端向外发送的梯度加掩码后的数据量: {comm_stats.client_comm_stats['masked_gradients_size']:.0f} Byte")
                output_lines.append(f"  客户端向外发送的对掩码进行公钥加密的数据量: {comm_stats.client_comm_stats['encrypted_masks_size']:.0f} Byte")
                output_lines.append(f"  客户端向外发送的致盲部分承诺的数据量: {comm_stats.client_comm_stats['blind_commitments_size']:.0f} Byte")
                output_lines.append(f"  客户端向外发送的完整承诺的数据量: {comm_stats.client_comm_stats['full_commitments_size']:.0f} Byte")
                output_lines.append(f"  从服务器S0接收的聚合后的梯度总和的数据量: {comm_stats.client_comm_stats['aggregated_masked_gradients_size']:.0f} Byte")
                output_lines.append(f"  从服务器S0接收的聚合后的致盲部分承诺的数据量: {comm_stats.client_comm_stats['aggregated_blind_commitments_size']:.0f} Byte")
                output_lines.append(f"  从服务器S1接收的聚合后的掩码总和的数据量: {comm_stats.client_comm_stats['aggregated_masks_size']:.0f} Byte")
                output_lines.append(f"  从服务器S1接收的完整承诺的数据量: {comm_stats.client_comm_stats['aggregated_full_commitments_size']:.0f} Byte")
            except Exception as e:
                output_lines.append(f"  通信开销统计: 无法获取数据 ({str(e)})")
        
        # 这里可以添加通信开销的输出，但当前通信开销统计在其他模块中
        
        # 打印到控制台
        for line in output_lines:
            print(line)
        
        # 保存到文件
        filename = f"performance_stats_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        save_dir = os.path.join(os.getcwd(), "save")
        filepath = os.path.join(save_dir, filename)
        
        # 确保目录存在
        os.makedirs(save_dir, exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            for line in output_lines:
                f.write(line + "\n")
        
        print(f"\n性能统计结果已保存到文件: {filepath}")


class OperationTimer:
    """
    操作计时器装饰器类
    用于自动记录操作耗时
    """
    
    def __init__(self, tracker, operation_name, component="client"):
        """
        初始化计时器
        
        Args:
            tracker (PerformanceTracker): 性能跟踪器实例
            operation_name (str): 操作名称
            component (str): 组件类型 ("client", "s0", "s1")
        """
        self.tracker = tracker
        self.operation_name = operation_name
        self.component = component
        self.start_time = None

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.time() - self.start_time
        if self.component == "client":
            self.tracker.record_client_operation(self.operation_name, duration)
        elif self.component == "s0":
            self.tracker.record_s0_operation(self.operation_name, duration)
        elif self.component == "s1":
            self.tracker.record_s1_operation(self.operation_name, duration)


class GlobalPerformanceManager:
    """
    全局性能管理器
    用于管理整个系统的性能统计
    """
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(GlobalPerformanceManager, cls).__new__(cls)
            cls._instance.tracker = PerformanceTracker()
        return cls._instance
    
    def __init__(self):
        # 避免重复初始化
        if hasattr(self, 'initialized'):
            return
        self.initialized = True
        pass

    def get_tracker(self):
        """获取性能跟踪器实例"""
        return self.tracker

    def collect_client_stats(self, clients):
        """从客户端收集性能数据"""
        for client in clients:
            if hasattr(client, 'round_count') and client.round_count > 0:
                self.tracker.client_stats['total_mask_grad_enc_time'] += getattr(client, 'total_mask_grad_enc_time', 0)
                self.tracker.client_stats['total_pk_mask_enc_time'] += getattr(client, 'total_pk_mask_enc_time', 0)
                self.tracker.client_stats['total_commitment_time'] += getattr(client, 'total_commitment_time', 0)
                self.tracker.client_stats['total_verification_time'] += getattr(client, 'total_verification_time', 0)
                self.tracker.client_stats['total_unmask_time'] += getattr(client, 'total_unmask_time', 0)

    def collect_server_stats(self, s0, s1):
        """从服务器收集性能数据"""
        # S0服务器数据
        self.tracker.s0_stats['total_agg_masked_updates_time'] = getattr(s0, 'total_agg_masked_updates_time', 0)
        self.tracker.s0_stats['total_agg_commitments_time'] = getattr(s0, 'total_agg_commitments_time', 0)
        
        # S1服务器数据
        self.tracker.s1_stats['total_decrypt_time'] = getattr(s1, 'total_decrypt_time', 0)
        self.tracker.s1_stats['total_agg_masks_time'] = getattr(s1, 'total_agg_masks_time', 0)
        self.tracker.s1_stats['total_agg_commitments_time'] = getattr(s1, 'total_agg_commitments_time', 0)

    def print_stats(self):
        """打印性能统计"""
        self.tracker.print_performance_stats()