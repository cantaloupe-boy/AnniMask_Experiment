
import argparse

def args_parser():
    parser = argparse.ArgumentParser()
    # 联邦学习参数
    parser.add_argument('--epochs', type=int, default=1, help="rounds of training")
    parser.add_argument('--num_users', type=int, default=100, help="number of users: K")
    parser.add_argument('--frac', type=float, default=1, help="the fraction of clients: C")
    parser.add_argument('--dropout_rate', type=float, default=0.15, help="client dropout rate (default: 0.1)")
    parser.add_argument('--local_ep', type=int, default=5, help="the number of local epochs: E")
    parser.add_argument('--local_bs', type=int, default=32, help="local batch size: B")
    parser.add_argument('--lr', type=float, default=0.001, help="learning rate")
    parser.add_argument('--momentum', type=float, default=0.5, help="SGD momentum (default: 0.5)")


    # 模型参数
    parser.add_argument('--model', type=str, default='mlp', help='model name')
    parser.add_argument('--dataset', type=str, default='mnist', help="name of dataset")
    parser.add_argument('--num_classes', type=int, default=10, help="number of classes")
    parser.add_argument('--num_channels', type=int, default=1, help='number of channels for CNN input (1 for MNIST, 3 for CIFAR)')

    # 隐私参数（新增）
    parser.add_argument('--epsilon', type=float, default=0.2, help="privacy budget (default: 1.0)")
    parser.add_argument('--delta', type=float, default=1e-5, help="approximate DP parameter (default: 1e-5)")
    parser.add_argument('--sensitivity', type=float, default=0.1, help="sensitivity for DP noise (default: 0.5)")

    # 设备参数
    parser.add_argument('--gpu', type=int, default=0, help="GPU ID, -1 for CPU")
    parser.add_argument('--iid', type=int, default=1, help='whether i.i.d or not')

    # 新增实验类型参数（保持与原有风格一致）
    parser.add_argument('--exp_type', type=str, default='dropout_study',
                        choices=['dropout_study', 'epochs_study'],
                        help="实验类型: dropout_study(掉线率研究)或epochs_study(训练轮次研究)")
    parser.add_argument('--exp_id', type=int, default=1,
                        help="实验序号，用于区分同一参数的多次实验")

    args = parser.parse_args()
    return args

