import argparse


def args_parser():
    parser = argparse.ArgumentParser()
    # 联邦学习参数
    parser.add_argument('--epochs', type=int, default=10, help="训练轮数")
    parser.add_argument('--num_users', type=int, default=10, help="用户数量")
    parser.add_argument('--frac', type=float, default=1, help="每轮选择的用户比例")
    parser.add_argument('--local_ep', type=int, default=5, help="本地训练轮数")
    parser.add_argument('--local_bs', type=int, default=32, help="本地批量大小")
    parser.add_argument('--lr', type=float, default=0.001, help="学习率")
    parser.add_argument('--momentum', type=float, default=0.5, help="SGD动量")
    parser.add_argument('--dropout_rate', type=float, default=0.15, help="客户端掉线率 (default: 0.1)")

    # 模型参数
    parser.add_argument('--model', type=str, default='mlp', help='模型名称')
    parser.add_argument('--dataset', type=str, default='mnist', help="数据集名称")
    parser.add_argument('--num_classes', type=int, default=10, help="类别数量")
    parser.add_argument('--num_channels', type=int, default=1, help='输入通道数')

    # 安全参数
    parser.add_argument('--threshold', type=int, default=None, help="秘密共享门限值(默认num_users*2/3)")
    parser.add_argument('--prime', type=int, default=2305843009213693951, help="大素数")

    # 设备参数
    parser.add_argument('--gpu', type=int, default=0, help="GPU ID")
    parser.add_argument('--iid', type=int, default=1, help="是否IID分布")

    # 新增实验类型参数（保持与原有风格一致）
    parser.add_argument('--exp_type', type=str, default='dropout_study',
                        choices=['dropout_study', 'epochs_study'],
                        help="实验类型: dropout_study(掉线率研究)或epochs_study(训练轮次研究)")
    parser.add_argument('--exp_id', type=int, default=1,
                        help="实验序号，用于区分同一参数的多次实验")

    args = parser.parse_args()
    if args.threshold is None:
        args.threshold = max(3, args.num_users * args.frac // 2 + 1)

    return args