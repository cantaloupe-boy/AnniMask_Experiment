"""
性能统计输出模块
该模块用于格式化输出联邦学习系统中客户端和服务器的性能统计数据
"""

import datetime
import os
from utils.performance_tracker import PerformanceTracker
from utils.comm_stats import GlobalCommunicationManager


def print_performance_stats(client_stats, server_s0_stats, server_s1_stats, total_rounds, total_selected_clients, include_communication_stats=True, args=None, acc_train=None, loss_train=None, acc_test=None, loss_test=None):
    """
    打印格式化的性能统计信息并保存到文件
    
    Args:
        client_stats (dict): 客户端性能统计数据
        server_s0_stats (dict): S0服务器性能统计数据
        server_s1_stats (dict): S1服务器性能统计数据
        total_rounds (int): 总训练轮数
        total_selected_clients (int): 总被选中参与训练的客户端次数
        include_communication_stats (bool): 是否包含通信开销统计
        args: 参数配置对象
        acc_train: 训练准确率
        loss_train: 训练损失值
        acc_test: 测试准确率
        loss_test: 测试损失值
    """
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    output_lines = []
    
    # 添加标题
    output_lines.append("=== 联邦学习安全聚合协议开销统计 ===")
    
    # 【1.单个客户端计算开销】
    output_lines.append("\n【1.单个客户端计算开销】")
    output_lines.append(f"梯度掩码加密计算开销: {client_stats['avg_mask_grad_enc_time']*1000:.2f} ms")
    output_lines.append(f"掩码公钥加密计算开销: {client_stats['avg_pk_mask_enc_time']*1000:.2f} ms")
    output_lines.append(f"承诺计算操作计算开销: {client_stats['avg_commitment_time']*1000:.2f} ms")
    output_lines.append(f"解掩码操作计算开销: {client_stats['avg_unmask_time']*1000:.2f} ms")
    output_lines.append(f"承诺验证操作计算开销: {client_stats['avg_verification_time']*1000:.2f} ms")
    client_total_compute = (client_stats['avg_mask_grad_enc_time']*1000 + 
                           client_stats['avg_pk_mask_enc_time']*1000 + 
                           client_stats['avg_commitment_time']*1000 + 
                           client_stats['avg_unmask_time']*1000 + 
                           client_stats['avg_verification_time']*1000)
    output_lines.append(f"单个客户端总计算开销: {client_total_compute:.2f} ms")

    # 【2.服务器S0计算开销】
    output_lines.append("\n【2.服务器S0计算开销】")
    output_lines.append(f"掩码梯度聚合计算开销: {server_s0_stats['avg_agg_masked_updates_time']*1000:.2f} ms")
    output_lines.append(f"致盲承诺聚合计算开销: {server_s0_stats['avg_agg_commitments_time']*1000:.2f} ms")
    s0_total_compute = (server_s0_stats['avg_agg_masked_updates_time']*1000 + 
                       server_s0_stats['avg_agg_commitments_time']*1000)
    output_lines.append(f"S0服务器总计算开销: {s0_total_compute:.2f} ms")

    # 【3.服务器S1计算开销】
    output_lines.append("\n【3.服务器S1计算开销】")
    output_lines.append(f"掩码密文解密计算开销: {server_s1_stats['avg_decrypt_time']*1000:.2f} ms")
    output_lines.append(f"解密后掩码聚合计算开销: {server_s1_stats['avg_agg_masks_time']*1000:.2f} ms")
    output_lines.append(f"完整承诺聚合计算开销: {server_s1_stats['avg_agg_commitments_time']*1000:.2f} ms")
    s1_total_compute = (server_s1_stats['avg_decrypt_time']*1000 + 
                       server_s1_stats['avg_agg_masks_time']*1000 + 
                       server_s1_stats['avg_agg_commitments_time']*1000)
    output_lines.append(f"S1服务器总计算开销: {s1_total_compute:.2f} ms")

    # 【4.协议运行计算开销】
    output_lines.append("\n【4.协议运行计算开销】")
    protocol_allowed_compute = client_total_compute + max(s0_total_compute, s1_total_compute)
    output_lines.append(f"协议允许计算开销: {protocol_allowed_compute:.2f} ms")

    # 【5.单个客户端通信开销】
    if include_communication_stats:
        output_lines.append("\n【5.单个客户端通信开销】")
        # 从通信管理器获取统计信息
        comm_manager = GlobalCommunicationManager()
        comm_stats = comm_manager.comm_stats
        
        # 直接使用客户端通信统计数据
        avg_client_stats = comm_stats.client_comm_stats
        
        output_lines.append(f"梯度加掩码后数据量: {avg_client_stats['masked_gradients_size']:.2f} bytes")
        output_lines.append(f"掩码公钥加密数据量: {avg_client_stats['encrypted_masks_size']:.2f} bytes")
        output_lines.append(f"致盲部分承诺数据量: {avg_client_stats['blind_commitments_size']:.2f} bytes")
        output_lines.append(f"完整承诺数据量: {avg_client_stats['full_commitments_size']:.2f} bytes")
        
        # 从S0接收的数据量
        output_lines.append(f"从S0接收聚合梯度数据量: {avg_client_stats['aggregated_masked_gradients_size']:.2f} bytes")
        output_lines.append(f"从S0接收聚合承诺数据量: {avg_client_stats['aggregated_blind_commitments_size']:.2f} bytes")
        # 从S1接收的数据量
        output_lines.append(f"从S1接收聚合掩码数据量: {avg_client_stats['aggregated_masks_size']:.2f} bytes")
        output_lines.append(f"从S1接收完整承诺数据量: {avg_client_stats['aggregated_full_commitments_size']:.2f} bytes")
        
        # 计算单个客户端总通信开销
        client_total_comm = (avg_client_stats['masked_gradients_size'] + 
                            avg_client_stats['encrypted_masks_size'] + 
                            avg_client_stats['blind_commitments_size'] + 
                            avg_client_stats['full_commitments_size'] + 
                            avg_client_stats['aggregated_masked_gradients_size'] + 
                            avg_client_stats['aggregated_blind_commitments_size'] + 
                            avg_client_stats['aggregated_masks_size'] + 
                            avg_client_stats['aggregated_full_commitments_size'])
        output_lines.append(f"单个客户端总通信开销: {client_total_comm:.2f} bytes")

        # 【6.服务器S0通信开销】
        output_lines.append("\n【6.服务器S0通信开销】")
        avg_s0_stats = comm_stats.get_s0_avg_comm_stats()
        output_lines.append(f"接收客户端梯度总和(加掩码)数据量: {avg_s0_stats['received_masked_gradients_total_size']:.2f} bytes")
        output_lines.append(f"接收客户端致盲承诺总和数据量: {avg_s0_stats['received_blind_commitments_total_size']:.2f} bytes")
        output_lines.append(f"发送给客户端聚合梯度数据量: {avg_s0_stats['sent_aggregated_masked_gradients_size']:.2f} bytes")
        output_lines.append(f"发送给客户端聚合承诺数据量: {avg_s0_stats['sent_aggregated_blind_commitments_size']:.2f} bytes")
        
        s0_total_comm = (avg_s0_stats['received_masked_gradients_total_size'] + 
                        avg_s0_stats['received_blind_commitments_total_size'] + 
                        avg_s0_stats['sent_aggregated_masked_gradients_size'] + 
                        avg_s0_stats['sent_aggregated_blind_commitments_size'])
        output_lines.append(f"S0服务器总通信开销: {s0_total_comm:.2f} bytes")

        # 【7.服务器S1通信开销】
        output_lines.append("\n【7.服务器S1通信开销】")
        avg_s1_stats = comm_stats.get_s1_avg_comm_stats()
        output_lines.append(f"接收客户端加密掩码总和数据量: {avg_s1_stats['received_encrypted_masks_total_size']:.2f} bytes")
        output_lines.append(f"接收客户端完整承诺总和数据量: {avg_s1_stats['received_full_commitments_total_size']:.2f} bytes")
        output_lines.append(f"发送给客户端聚合掩码数据量: {avg_s1_stats['sent_aggregated_masks_size']:.2f} bytes")
        output_lines.append(f"发送给客户端聚合承诺数据量: {avg_s1_stats['sent_aggregated_full_commitments_size']:.2f} bytes")
        
        s1_total_comm = (avg_s1_stats['received_encrypted_masks_total_size'] + 
                        avg_s1_stats['received_full_commitments_total_size'] + 
                        avg_s1_stats['sent_aggregated_masks_size'] + 
                        avg_s1_stats['sent_aggregated_full_commitments_size'])
        output_lines.append(f"S1服务器总通信开销数据量: {s1_total_comm:.2f} bytes")

        # 【8.协议运行通信开销】
        output_lines.append("\n【8.协议运行通信开销】")
        # 计算在线客户端数量（考虑掉线率）
        online_clients = int(args.num_users * (1 - args.dropout_rate)) if args and hasattr(args, 'num_users') and hasattr(args, 'dropout_rate') else 1
        total_comm = client_total_comm * online_clients + s0_total_comm + s1_total_comm
        output_lines.append(f"总通信开销: {total_comm:.2f} bytes")
    
    # 【9.准确率与损失值测试结果】
    output_lines.append("\n【9.准确率与损失值测试结果】")
    if acc_train is not None:
        output_lines.append(f"训练准确率: {acc_train:.2f}%")
    else:
        output_lines.append("训练准确率: N/A%")
    if loss_train is not None:
        output_lines.append(f"训练损失值: {loss_train:.4f}")
    else:
        output_lines.append("训练损失值: N/A")
    if acc_test is not None:
        output_lines.append(f"测试准确率: {acc_test:.2f}%")
    else:
        output_lines.append("测试准确率: N/A%")
    if loss_test is not None:
        output_lines.append(f"测试损失值: {loss_test:.4f}")
    else:
        output_lines.append("测试损失值: N/A")

    # 【10.实验配置】
    output_lines.append("\n【10.实验配置】")
    if args is not None:
        output_lines.append(f"本地训练轮数: {args.local_ep}")
        output_lines.append(f"本地批量大小: {args.local_bs}")
        output_lines.append(f"学习率: {args.lr}")
        output_lines.append(f"SGD动量: {args.momentum}")
        output_lines.append(f"客户端数量: {args.num_users}")
        output_lines.append(f"掉线率: {args.dropout_rate}")
        output_lines.append(f"总训练轮数: {args.epochs}")
    else:
        output_lines.append("本地训练轮数: N/A")
        output_lines.append("本地批量大小: N/A")
        output_lines.append("学习率: N/A")
        output_lines.append("SGD动量: N/A")
        output_lines.append("客户端数量: N/A")
        output_lines.append("掉线率: N/A")
        output_lines.append("总训练轮数: N/A")
    
    # 打印到控制台
    for line in output_lines:
        print(line)
    
    # 保存到文件
    if args is not None:
        filename = f"fed_{args.model}_{args.dataset}_{args.dropout_rate}_{args.num_users}_{args.epochs}_{args.exp_id}.txt"
    else:
        filename = f"performance_stats_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    save_dir = os.path.join(os.getcwd(), "save")
    filepath = os.path.join(save_dir, filename)
    
    # 确保目录存在
    os.makedirs(save_dir, exist_ok=True)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        for line in output_lines:
            f.write(line + "\n")
    
    print(f"\n📊 性能统计结果已保存到文件: {filepath}")


def generate_performance_stats(S0, S1, clients, args, total_selected_clients, acc_train=None, loss_train=None, acc_test=None, loss_test=None):
    """
    生成性能统计数据
    
    Args:
        S0: S0服务器实例
        S1: S1服务器实例
        clients: 客户端列表
        args: 参数配置
        total_selected_clients: 总被选中参与训练的客户端次数
        acc_train: 训练准确率
        loss_train: 训练损失值
        acc_test: 测试准确率
        loss_test: 测试损失值
    """
    # 计算参与训练的客户端数量
    trained_clients = [client for client in clients if client.round_count > 0]
    total_trained_clients = len(trained_clients)
    
    if total_trained_clients > 0:
        # 计算客户端统计数据
        client_stats = {
            'total_mask_grad_enc_time': sum(getattr(client, 'total_mask_grad_enc_time', 0) for client in trained_clients),  # 新增统计项
            'total_pk_mask_enc_time': sum(getattr(client, 'total_pk_mask_enc_time', 0) for client in trained_clients),  # 新增统计项：对掩码进行公钥加密的时间
            'total_commitment_time': sum(getattr(client, 'total_commitment_time', 0) for client in trained_clients),
            'total_verification_time': sum(getattr(client, 'total_verification_time', 0) for client in trained_clients),
            'total_unmask_time': sum(getattr(client, 'total_unmask_time', 0) for client in trained_clients),
        }
        
        # 计算客户端平均时间
        total_rounds = args.epochs
        client_stats.update({
            'avg_mask_grad_enc_time': client_stats['total_mask_grad_enc_time'] / total_selected_clients if total_selected_clients > 0 else 0,  # 新增统计项
            'avg_pk_mask_enc_time': client_stats['total_pk_mask_enc_time'] / total_selected_clients if total_selected_clients > 0 else 0,  # 新增统计项：对掩码进行公钥加密的平均时间
            'avg_commitment_time': client_stats['total_commitment_time'] / total_selected_clients if total_selected_clients > 0 else 0,
            'avg_verification_time': client_stats['total_verification_time'] / total_selected_clients if total_selected_clients > 0 else 0,
            'avg_unmask_time': client_stats['total_unmask_time'] / total_selected_clients if total_selected_clients > 0 else 0,
        })
        
        # 计算S0服务器统计数据
        server_s0_stats = {
            'total_agg_masked_updates_time': S0.total_agg_masked_updates_time,
            'total_agg_commitments_time': S0.total_agg_commitments_time,
            'avg_agg_masked_updates_time': S0.total_agg_masked_updates_time / S0.round_count if S0.round_count > 0 else 0,
            'avg_agg_commitments_time': S0.total_agg_commitments_time / S0.round_count if S0.round_count > 0 else 0,
        }
        
        # 计算S1服务器统计数据
        server_s1_stats = {
            'total_decrypt_time': S1.total_decrypt_time,
            'total_agg_masks_time': S1.total_agg_masks_time,
            'total_agg_commitments_time': S1.total_agg_commitments_time,
            'avg_decrypt_time': S1.total_decrypt_time / S1.round_count if S1.round_count > 0 else 0,
            'avg_agg_masks_time': S1.total_agg_masks_time / S1.round_count if S1.round_count > 0 else 0,
            'avg_agg_commitments_time': S1.total_agg_commitments_time / S1.round_count if S1.round_count > 0 else 0,
        }
        
        # 打印性能统计
        print_performance_stats(client_stats, server_s0_stats, server_s1_stats, total_rounds, total_selected_clients, include_communication_stats=True, args=args, acc_train=acc_train, loss_train=loss_train, acc_test=acc_test, loss_test=loss_test)


def generate_unified_performance_stats(tracker: PerformanceTracker):
    """
    使用统一的性能跟踪器生成性能统计数据
    
    Args:
        tracker (PerformanceTracker): 性能跟踪器实例
    """
    tracker.print_performance_stats(include_communication_stats=True)