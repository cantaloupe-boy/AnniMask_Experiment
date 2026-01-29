"""
通信开销统计模块
该模块用于统计联邦学习系统中各组件的通信开销数据
"""

import time
import datetime
import os
import json


class CommunicationStats:
    """
    通信开销统计器
    用于收集、计算和输出通信开销统计数据
    """
    
    def __init__(self):
        # 客户端通信开销统计
        self.client_comm_stats = {
            'masked_gradients_size': 0.0,      # 梯度加掩码后的数据量大小（字节）
            'encrypted_masks_size': 0.0,      # 对掩码进行公钥加密后的数据量大小（字节）
            'blind_commitments_size': 0.0,    # 致盲部分承诺的数据量大小（字节）
            'full_commitments_size': 0.0,     # 完整承诺的数据量大小（字节）
            'aggregated_masked_gradients_size': 0.0,  # 从服务器S0接收的聚合后的梯度总和的数据量大小（字节）
            'aggregated_blind_commitments_size': 0.0, # 从服务器S0接收的聚合后的致盲部分承诺的数据量大小（字节）
            'aggregated_masks_size': 0.0,             # 从服务器S1接收的聚合后的掩码总和的数据量大小（字节）
            'aggregated_full_commitments_size': 0.0,  # 从服务器S1接收的完整承诺的数据量大小（字节）
        }
        
        # 服务器S0通信开销统计
        self.s0_comm_stats = {
            'received_masked_gradients_total_size': 0.0,      # 接收所有客户端发送过来的梯度总和（加掩码后）的数据量
            'received_blind_commitments_total_size': 0.0,     # 接收所有客户端发送过来的所有致盲部分承诺总和的数据量
            'sent_aggregated_masked_gradients_size': 0.0,     # 发送给客户端的聚合后的梯度总和的数据量
            'sent_aggregated_blind_commitments_size': 0.0,    # 发送给客户端的聚合后的致盲部分承诺的数据量
        }
        
        # 服务器S0通信开销统计 - 多轮累计
        self.s0_comm_stats_cumulative = {
            'received_masked_gradients_total_size': 0.0,      # 接收所有客户端发送过来的梯度总和（加掩码后）的数据量（累计）
            'received_blind_commitments_total_size': 0.0,     # 接收所有客户端发送过来的所有致盲部分承诺总和的数据量（累计）
            'sent_aggregated_masked_gradients_size': 0.0,     # 发送给客户端的聚合后的梯度总和的数据量（累计）
            'sent_aggregated_blind_commitments_size': 0.0,    # 发送给客户端的聚合后的致盲部分承诺的数据量（累计）
        }
        
        # 服务器S1通信开销统计
        self.s1_comm_stats = {
            'received_encrypted_masks_total_size': 0.0,      # 接收所有客户端发送过来的掩码（加掩码被公钥后的）的数据量总和
            'received_full_commitments_total_size': 0.0,      # 接收所有客户端发送过来的所有完整承诺的数据量总和
            'sent_aggregated_masks_size': 0.0,                # 发送给客户端的聚合后的掩码的数据量总和
            'sent_aggregated_full_commitments_size': 0.0,     # 发送给客户端的聚合后的完整承诺的数据量
        }
        
        # 服务器S1通信开销统计 - 多轮累计
        self.s1_comm_stats_cumulative = {
            'received_encrypted_masks_total_size': 0.0,      # 接收所有客户端发送过来的掩码（加掩码被公钥后的）的数据量总和（累计）
            'received_full_commitments_total_size': 0.0,      # 接收所有客户端发送过来的所有完整承诺的数据量总和（累计）
            'sent_aggregated_masks_size': 0.0,                # 发送给客户端的聚合后的掩码的数据量总和（累计）
            'sent_aggregated_full_commitments_size': 0.0,     # 发送给客户端的聚合后的完整承诺的数据量（累计）
        }
        
        # 轮次计数
        self.round_count = 0

    def record_client_communication(self, operation_name, size):
        """
        记录客户端通信数据量
        
        Args:
            operation_name (str): 操作名称
            size (float): 数据量大小（字节）
        """
        if operation_name in self.client_comm_stats:
            self.client_comm_stats[operation_name] = size
    
    def record_server_communication(self, operation_name, size):
        """
        记录服务器通信数据量（用于客户端接收的数据）
        
        Args:
            operation_name (str): 操作名称
            size (float): 数据量大小（字节）
        """
        if operation_name in self.client_comm_stats:
            self.client_comm_stats[operation_name] = size
    
    def record_s0_communication(self, operation_name, size):
        """
        记录服务器S0通信数据量
        
        Args:
            operation_name (str): 操作名称
            size (float): 数据量大小（字节）
        """
        if operation_name in self.s0_comm_stats:
            self.s0_comm_stats[operation_name] = size
    
    def record_s0_communication_cumulative(self, operation_name, size):
        """
        累加服务器S0通信数据量（用于多轮平均计算）
        
        Args:
            operation_name (str): 操作名称
            size (float): 数据量大小（字节）
        """
        if operation_name in self.s0_comm_stats_cumulative:
            self.s0_comm_stats_cumulative[operation_name] += size
    
    def record_s1_communication(self, operation_name, size):
        """
        记录服务器S1通信数据量
        
        Args:
            operation_name (str): 操作名称
            size (float): 数据量大小（字节）
        """
        if operation_name in self.s1_comm_stats:
            self.s1_comm_stats[operation_name] = size
    
    def record_s1_communication_cumulative(self, operation_name, size):
        """
        累加服务器S1通信数据量（用于多轮平均计算）
        
        Args:
            operation_name (str): 操作名称
            size (float): 数据量大小（字节）
        """
        if operation_name in self.s1_comm_stats_cumulative:
            self.s1_comm_stats_cumulative[operation_name] += size
    
    def increment_round_count(self):
        """
        增加轮次计数
        """
        self.round_count += 1
    
    def get_s0_avg_comm_stats(self):
        """
        获取服务器S0的平均通信统计数据
        
        Returns:
            dict: 平均通信统计数据
        """
        avg_stats = {}
        if self.round_count > 0:
            for key, value in self.s0_comm_stats_cumulative.items():
                avg_stats[key] = value / self.round_count
        else:
            for key in self.s0_comm_stats_cumulative.keys():
                avg_stats[key] = 0.0
        return avg_stats

    def get_s1_avg_comm_stats(self):
        """
        获取服务器S1的平均通信统计数据
        
        Returns:
            dict: 平均通信统计数据
        """
        avg_stats = {}
        if self.round_count > 0:
            for key, value in self.s1_comm_stats_cumulative.items():
                avg_stats[key] = value / self.round_count
        else:
            for key in self.s1_comm_stats_cumulative.keys():
                avg_stats[key] = 0.0
        return avg_stats

    def print_communication_stats(self):
        """
        打印格式化的通信开销统计信息（不保存文件，因为将与性能统计合并保存）
        """
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        output_lines = []
        output_lines.append(f"\n[{timestamp}] === 通信开销统计 ===")
        
        output_lines.append("1. 客户端通信开销:")
        output_lines.append(f"  客户端向外发送的梯度加掩码后的数据量: {self.client_comm_stats['masked_gradients_size']:.0f} Byte")
        output_lines.append(f"  客户端向外发送的对掩码进行公钥加密的数据量: {self.client_comm_stats['encrypted_masks_size']:.0f} Byte")
        output_lines.append(f"  客户端向外发送的致盲部分承诺的数据量: {self.client_comm_stats['blind_commitments_size']:.0f} Byte")
        output_lines.append(f"  客户端向外发送的完整承诺的数据量: {self.client_comm_stats['full_commitments_size']:.0f} Byte")
        output_lines.append(f"  从服务器S0接收的聚合后的梯度总和的数据量: {self.client_comm_stats['aggregated_masked_gradients_size']:.0f} Byte")
        output_lines.append(f"  从服务器S0接收的聚合后的致盲部分承诺的数据量: {self.client_comm_stats['aggregated_blind_commitments_size']:.0f} Byte")
        output_lines.append(f"  从服务器S1接收的聚合后的掩码总和的数据量: {self.client_comm_stats['aggregated_masks_size']:.0f} Byte")
        output_lines.append(f"  从服务器S1接收的完整承诺的数据量: {self.client_comm_stats['aggregated_full_commitments_size']:.0f} Byte")
        
        # 服务器S0通信开销统计
        if self.round_count > 1:
            # 多轮平均值
            avg_s0_stats = self.get_s0_avg_comm_stats()
            output_lines.append(f"\n2. 服务器S0通信开销 (平均值, {self.round_count} 轮):")
            output_lines.append(f"  接收所有客户端发送过来的梯度总和（加掩码后）的数据量: {avg_s0_stats['received_masked_gradients_total_size']:.0f} Byte")
            output_lines.append(f"  接收所有客户端发送过来的所有致盲部分承诺总和的数据量: {avg_s0_stats['received_blind_commitments_total_size']:.0f} Byte")
            output_lines.append(f"  发送给客户端的聚合后的梯度总和的数据量: {avg_s0_stats['sent_aggregated_masked_gradients_size']:.0f} Byte")
            output_lines.append(f"  发送给客户端的聚合后的致盲部分承诺的数据量: {avg_s0_stats['sent_aggregated_blind_commitments_size']:.0f} Byte")
        else:
            # 单轮值
            output_lines.append(f"\n2. 服务器S0通信开销:")
            output_lines.append(f"  接收所有客户端发送过来的梯度总和（加掩码后）的数据量: {self.s0_comm_stats['received_masked_gradients_total_size']:.0f} Byte")
            output_lines.append(f"  接收所有客户端发送过来的所有致盲部分承诺总和的数据量: {self.s0_comm_stats['received_blind_commitments_total_size']:.0f} Byte")
            output_lines.append(f"  发送给客户端的聚合后的梯度总和的数据量: {self.s0_comm_stats['sent_aggregated_masked_gradients_size']:.0f} Byte")
            output_lines.append(f"  发送给客户端的聚合后的致盲部分承诺的数据量: {self.s0_comm_stats['sent_aggregated_blind_commitments_size']:.0f} Byte")
        
        # 服务器S1通信开销统计
        if self.round_count > 1:
            # 多轮平均值
            avg_s1_stats = self.get_s1_avg_comm_stats()
            output_lines.append(f"\n3. 服务器S1通信开销 (平均值, {self.round_count} 轮):")
            output_lines.append(f"  接收所有客户端发送过来的掩码（加掩码被公钥后的）的数据量总和: {avg_s1_stats['received_encrypted_masks_total_size']:.0f} Byte")
            output_lines.append(f"  接收所有客户端发送过来的所有完整承诺的数据量总和: {avg_s1_stats['received_full_commitments_total_size']:.0f} Byte")
            output_lines.append(f"  发送给客户端的聚合后的掩码的数据量总和: {avg_s1_stats['sent_aggregated_masks_size']:.0f} Byte")
            output_lines.append(f"  发送给客户端的聚合后的完整承诺的数据量: {avg_s1_stats['sent_aggregated_full_commitments_size']:.0f} Byte")
        else:
            # 单轮值
            output_lines.append(f"\n3. 服务器S1通信开销:")
            output_lines.append(f"  接收所有客户端发送过来的掩码（加掩码被公钥后的）的数据量总和: {self.s1_comm_stats['received_encrypted_masks_total_size']:.0f} Byte")
            output_lines.append(f"  接收所有客户端发送过来的所有完整承诺的数据量总和: {self.s1_comm_stats['received_full_commitments_total_size']:.0f} Byte")
            output_lines.append(f"  发送给客户端的聚合后的掩码的数据量总和: {self.s1_comm_stats['sent_aggregated_masks_size']:.0f} Byte")
            output_lines.append(f"  发送给客户端的聚合后的完整承诺的数据量: {self.s1_comm_stats['sent_aggregated_full_commitments_size']:.0f} Byte")
        
        # 打印到控制台
        for line in output_lines:
            print(line)
        
        print(f"\n通信开销统计信息将在性能统计文件中保存")


class GlobalCommunicationManager:
    """
    全局通信管理器
    用于管理整个系统的通信统计
    """
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(GlobalCommunicationManager, cls).__new__(cls)
            cls._instance.comm_stats = CommunicationStats()
        return cls._instance
    
    def __init__(self):
        # 避免重复初始化
        if hasattr(self, 'initialized'):
            return
        self.initialized = True
        pass

    def get_comm_stats(self):
        """获取通信统计实例"""
        return self.comm_stats

    def print_stats(self):
        """打印通信统计"""
        self.comm_stats.print_communication_stats()