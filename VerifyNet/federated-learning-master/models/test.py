# # #!/usr/bin/env python
# # # -*- coding: utf-8 -*-
# # # @python: 3.6
# #
# # import torch
# # from torch import nn
# # import torch.nn.functional as F
# # from torch.utils.data import DataLoader
# #
# #
# # def test_img(net_g, datatest, args):
# #     net_g.eval()
# #     # testing
# #     test_loss = 0
# #     correct = 0
# #     data_loader = DataLoader(datatest, batch_size=args.bs)
# #     l = len(data_loader)
# #     for idx, (data, target) in enumerate(data_loader):
# #         if args.gpu != -1:
# #             data, target = data.cuda(), target.cuda()
# #         log_probs = net_g(data)
# #         # sum up batch loss
# #         test_loss += F.cross_entropy(log_probs, target, reduction='sum').item()
# #         # get the index of the max log-probability
# #         y_pred = log_probs.data.max(1, keepdim=True)[1]
# #         correct += y_pred.eq(target.data.view_as(y_pred)).long().cpu().sum()
# #
# #     test_loss /= len(data_loader.dataset)
# #     accuracy = 100.00 * correct / len(data_loader.dataset)
# #     if args.verbose:
# #         logger.info('\nTest set: Average loss: {:.4f} \nAccuracy: {}/{} ({:.2f}%)\n'.format(
# #             test_loss, correct, len(data_loader.dataset), accuracy))
# #     return accuracy, test_loss
# #
#
# import torch
# from torch import nn
# import numpy as np
#
#
# def test_img(net_g, datatest, args):
#     """
#     测试模型性能
#
#     参数:
#         net_g: 全局模型
#         datatest: 测试数据集
#         args: 命令行参数
#     返回:
#         accuracy: 测试准确率
#         loss: 测试损失
#     """
#     net_g.eval()
#     test_loss = 0
#     correct = 0
#
#     # 使用args.bs作为批处理大小，如果不存在则使用默认值128
#     batch_size = args.bs if hasattr(args, 'bs') else 128
#
#     data_loader = torch.utils.data.DataLoader(
#         datatest,
#         batch_size=batch_size,
#         shuffle=False
#     )
#
#     criterion = nn.CrossEntropyLoss()
#
#     for idx, (data, target) in enumerate(data_loader):
#         data, target = data.to(args.device), target.to(args.device)
#         log_probs = net_g(data)
#         test_loss += criterion(log_probs, target).item()
#         y_pred = log_probs.data.max(1, keepdim=True)[1]
#         correct += y_pred.eq(target.data.view_as(y_pred)).long().cpu().sum()
#
#     test_loss /= len(data_loader.dataset)
#     accuracy = 100.00 * correct / len(data_loader.dataset)
#
#     return accuracy.item(), test_loss
#
#


import torch
from torch import nn
import numpy as np


def test_img(net_g, datatest, args):
    """
    测试模型性能

    参数:
        net_g: 全局模型
        datatest: 测试数据集
        args: 命令行参数
    返回:
        accuracy: 测试准确率
        loss: 测试损失
    """
    net_g.eval()
    test_loss = 0
    correct = 0

    # 使用args.bs作为批处理大小，如果不存在则使用默认值128
    batch_size = args.bs if hasattr(args, 'bs') else 128

    data_loader = torch.utils.data.DataLoader(
        datatest,
        batch_size=batch_size,
        shuffle=False
    )

    criterion = nn.CrossEntropyLoss()

    for idx, (data, target) in enumerate(data_loader):
        data, target = data.to(args.device), target.to(args.device)
        log_probs = net_g(data)
        # 累加批次总损失 (loss.item()是平均值 * batch_size)
        test_loss += criterion(log_probs, target).item() * data.size(0)
        y_pred = log_probs.data.max(1, keepdim=True)[1]
        correct += y_pred.eq(target.data.view_as(y_pred)).long().cpu().sum()

    test_loss /= len(data_loader.dataset)
    accuracy = 100.00 * correct / len(data_loader.dataset)

    return accuracy.item(), test_loss



