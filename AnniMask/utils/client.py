# from typing import Dict, Any, Tuple, List
# import torch
# from torch import nn
# from torch.utils.data import Dataset, DataLoader
# from .crypto_utils import LinearHomomorphicHash, CryptoUtils
# from .double_point_function import DoublePointFunction
#
# class DatasetSplit(Dataset):
#     def __init__(self, dataset, idxs):
#         self.dataset = dataset
#         self.idxs = list(idxs)
#
#     def __len__(self):
#         return len(self.idxs)
#
#     def __getitem__(self, item):
#         return self.dataset[self.idxs[item]]
#
# class FLClient:
#     def __init__(self,
#                  client_id: int,
#                  private_key,
#                  public_keys: Dict[int, Any],
#                  noise_pair: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
#                  redundant_noise: Dict[str, torch.Tensor],
#                  hash_params: Dict[str, Any],
#                  model_dim: Dict[str, int],
#                  args):
#         self.client_id = client_id
#         self.private_key = private_key
#         self.public_keys = public_keys
#         self.noise_pair = noise_pair
#         self.redundant_noise = redundant_noise
#         self.args = args
#         self.loss_func = nn.CrossEntropyLoss()
#         self.crypto_utils = CryptoUtils()
#         self.hash_funcs = {
#             name: LinearHomomorphicHash(
#                 hash_params['prime'],
#                 hash_params['generator'],
#                 dim
#             ) for name, dim in model_dim.items()
#         }
#
#         # 初始化Double Point Function
#         self.dpf = DoublePointFunction(k=3, num_users=args.num_users)
#
#     def update_noise_pairs(self, new_noise_pairs: Dict[str, Tuple[torch.Tensor, torch.Tensor]]):
#         self.noise_pair = new_noise_pairs
#
#     def update_redundant_noise(self, new_redundant_noise: Dict[str, torch.Tensor]):
#         self.redundant_noise = new_redundant_noise
#
#     def prepare_local_data(self, dataset, idxs):
#         self.ldr_train = DataLoader(DatasetSplit(dataset, idxs),
#                                     batch_size=self.args.local_bs,
#                                     shuffle=True)
#
#     def local_train(self, net) -> Tuple[Dict, Dict, float]:
#         net.train()
#         optimizer = torch.optim.SGD(net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
#
#         epoch_loss = []
#         for _ in range(self.args.local_ep):
#             batch_loss = []
#             for images, labels in self.ldr_train:
#                 images, labels = images.to(self.args.device), labels.to(self.args.device)
#                 optimizer.zero_grad()
#                 outputs = net(images)
#                 loss = self.loss_func(outputs, labels)
#                 loss.backward()
#                 optimizer.step()
#                 batch_loss.append(loss.item())
#             epoch_loss.append(sum(batch_loss) / len(batch_loss))
#         avg_loss = sum(epoch_loss) / len(epoch_loss)
#
#         server_data = {"server1": {}, "server2": {}}
#         broadcast_data = {"client_id": self.client_id, "layers": {}}
#
#         for name, param in net.named_parameters():
#             # 修改后掩码生成（保持类型一致）
#             mask1 = torch.tensor(
#                 self.dpf.f(self.client_id + self.args.lambda_0),
#                 dtype=torch.float32  # 改为float32与模型参数一致
#             ).to(self.args.device) / self.dpf.q  # 归一化到[0,1)
#
#             mask2 = torch.tensor(
#                 self.dpf.f(self.client_id + self.args.lambda_1),
#                 dtype=torch.float32
#             ).to(self.args.device) / self.dpf.q
#
#             # 确保形状匹配
#             mask1 = mask1.expand_as(param.data)
#             mask2 = mask2.expand_as(param.data)
#
#             # 添加归一化后的掩码
#             perturbed_p1 = (param.data + mask1).detach().clone()
#             perturbed_p2 = (param.data - mask2).detach().clone()
#
#             server_data["server1"][name] = perturbed_p1
#             server_data["server2"][name] = perturbed_p2
#
#             h1 = self.hash_funcs[name](perturbed_p1)
#             h2 = self.hash_funcs[name](perturbed_p2)
#
#             sig1 = self.crypto_utils.sign_data(
#                 self.private_key,
#                 f"{self.client_id}:{name}:{h1}".encode()
#             )
#             sig2 = self.crypto_utils.sign_data(
#                 self.private_key,
#                 f"{self.client_id}:{name}:{h2}".encode()
#             )
#
#             broadcast_data["layers"][name] = {
#                 "h1": h1, "h2": h2,
#                 "sig1": sig1, "sig2": sig2
#             }
#
#         return server_data, broadcast_data, avg_loss
#
#
#     # def verify_and_aggregate(self,
#     #                          server1_data: Dict,
#     #                          server2_data: Dict,
#     #                          compensation_noise: Dict[str, torch.Tensor],
#     #                          dropped_clients: List[int]) -> Dict[str, torch.Tensor]:
#     #     if not self._verify_server_signatures(server1_data, server2_data):
#     #         raise ValueError("服务器签名验证失败")
#     #
#     #     final_params = {}
#     #     online_clients = server1_data['online_clients']
#     #     device = server1_data['params'][next(iter(server1_data['params']))].device
#     #
#     #     for name in server1_data['params']:
#     #         # 初始化补偿噪声（使用float32保持与模型参数一致）
#     #         compensation = torch.zeros_like(server1_data['params'][name], dtype=torch.float32)
#     #
#     #         # 计算掉线客户端的掩码差（归一化到[0,1)）
#     #         for client_id in dropped_clients:
#     #             mask1_val = self.dpf.f(client_id + self.args.lambda_0) / self.dpf.q  # 归一化
#     #             mask2_val = self.dpf.f(client_id + self.args.lambda_1) / self.dpf.q
#     #
#     #             mask_diff = torch.tensor(mask1_val - mask2_val,
#     #                                      dtype=torch.float32).to(device)
#     #             compensation += mask_diff.expand_as(compensation)
#     #
#     #         # 安全聚合（全部使用float32）
#     #         agg = (server1_data['params'][name] +
#     #                server2_data['params'][name] +
#     #                compensation) / (2 * online_clients)
#     #
#     #         final_params[name] = agg
#     #
#     #     return final_params
#     #
#     # def _verify_server_signatures(self, server1_data: Dict, server2_data: Dict) -> bool:
#     #     server1_id = len(self.public_keys) - 2
#     #     server2_id = len(self.public_keys) - 1
#     #
#     #     try:
#     #         # 验证服务器1的签名
#     #         for layer_name, server1_param in server1_data['params'].items():
#     #             h_server = self.hash_funcs[layer_name](server1_param)
#     #             sig_data = f"{server1_id}:{layer_name}:{h_server}".encode()
#     #             if not self.crypto_utils.verify_signature(
#     #                     self.public_keys[server1_id],
#     #                     sig_data,
#     #                     server2_data['signatures'][layer_name]
#     #             ):
#     #                 print(f"Server {server1_id} layer {layer_name} signature verification failed")
#     #                 return False
#     #
#     #         # 验证服务器2的签名
#     #         for layer_name, server2_param in server2_data['params'].items():
#     #             h_server = self.hash_funcs[layer_name](server2_param)
#     #             sig_data = f"{server2_id}:{layer_name}:{h_server}".encode()
#     #             if not self.crypto_utils.verify_signature(
#     #                     self.public_keys[server2_id],
#     #                     sig_data,
#     #                     server1_data['signatures'][layer_name]
#     #             ):
#     #                 print(f"Server {server2_id} layer {layer_name} signature verification failed")
#     #                 return False
#     #
#     #         return True
#     #     except Exception as e:
#     #         print(f"Signature verification error: {str(e)}")
#     #         return False
#
#     def verify_server_data(self, server1_data: Dict, server2_data: Dict) -> bool:
#         """独立验证方法（原_verify_server_signatures）"""
#         server1_id = len(self.public_keys) - 2
#         server2_id = len(self.public_keys) - 1
#
#         try:
#             # 验证服务器1签名
#             for layer_name, server1_param in server1_data['params'].items():
#                 h_server = self.hash_funcs[layer_name](server1_param)
#                 sig_data = f"{server1_id}:{layer_name}:{h_server}".encode()
#                 if not self.crypto_utils.verify_signature(
#                         self.public_keys[server1_id],
#                         sig_data,
#                         server2_data['signatures'][layer_name]
#                 ):
#                     print(f"Server {server1_id} layer {layer_name} 签名验证失败")
#                     return False
#
#             # 验证服务器2签名
#             for layer_name, server2_param in server2_data['params'].items():
#                 h_server = self.hash_funcs[layer_name](server2_param)
#                 sig_data = f"{server2_id}:{layer_name}:{h_server}".encode()
#                 if not self.crypto_utils.verify_signature(
#                         self.public_keys[server2_id],
#                         sig_data,
#                         server1_data['signatures'][layer_name]
#                 ):
#                     print(f"Server {server2_id} layer {layer_name} 签名验证失败")
#                     return False
#
#             return True
#         except Exception as e:
#             print(f"签名验证异常: {str(e)}")
#             return False
#
#     def calculate_dropout_compensation(self,
#                                        server_data: Dict,
#                                        dropped_clients: List[int]) -> Dict[str, torch.Tensor]:
#         """独立计算掉线客户端掩码"""
#         device = server_data['params'][next(iter(server_data['params']))].device
#         compensation = {}
#
#         for name in server_data['params']:
#             layer_comp = torch.zeros_like(server_data['params'][name], dtype=torch.float32).to(device)
#
#             for client_id in dropped_clients:
#                 mask1_val = self.dpf.f(client_id + self.args.lambda_0) / self.dpf.q
#                 mask2_val = self.dpf.f(client_id + self.args.lambda_1) / self.dpf.q
#                 mask_diff = torch.tensor(mask1_val - mask2_val, dtype=torch.float32).to(device)
#                 layer_comp += mask_diff.expand_as(layer_comp)
#
#             compensation[name] = layer_comp
#         return compensation
#
#     def aggregate_params(self,
#                          server1_data: Dict,
#                          server2_data: Dict,
#                          compensation: Dict[str, torch.Tensor],
#                          online_clients: int) -> Dict[str, torch.Tensor]:
#         """独立聚合方法"""
#         final_params = {}
#         for name in server1_data['params']:
#             agg = (server1_data['params'][name] +
#                    server2_data['params'][name] +
#                    compensation[name]) / (2 * online_clients)
#             final_params[name] = agg
#         return final_params
#
#     # 原verify_and_aggregate方法改为调用三个子方法（保持兼容性）
#     def verify_and_aggregate(self, server1_data, server2_data, compensation_noise, dropped_clients):
#         if not self.verify_server_data(server1_data, server2_data):
#             raise ValueError("服务器验证失败")
#
#         compensation = self.calculate_dropout_compensation(server1_data, dropped_clients)
#         return self.aggregate_params(server1_data, server2_data, compensation,
#                                      server1_data['online_clients'])
#

from typing import Dict, Any, Tuple, List
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from .crypto_utils import LinearHomomorphicHash, CryptoUtils
from .double_point_function import DoublePointFunction

class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        return self.dataset[self.idxs[item]]

class FLClient:
    def __init__(self,
                 client_id: int,
                 private_key,
                 public_keys: Dict[int, Any],
                 noise_pair: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
                 redundant_noise: Dict[str, torch.Tensor],
                 hash_params: Dict[str, Any],
                 model_dim: Dict[str, int],
                 args):
        self.client_id = client_id
        self.private_key = private_key
        self.public_keys = public_keys
        self.noise_pair = noise_pair
        self.redundant_noise = redundant_noise
        self.args = args
        self.loss_func = nn.CrossEntropyLoss()
        self.crypto_utils = CryptoUtils()
        self.hash_funcs = {
            name: LinearHomomorphicHash(
                hash_params['prime'],
                hash_params['generator'],
                dim
            ) for name, dim in model_dim.items()
        }
        self.dpf = DoublePointFunction(k=3, num_users=args.num_users)
        self.u_i = None  # 将在初始化时设置

    def set_u_value(self, u_i):
        """设置客户端的u_i值"""
        self.u_i = u_i

    def update_noise_pairs(self, new_noise_pairs: Dict[str, Tuple[torch.Tensor, torch.Tensor]]):
        self.noise_pair = new_noise_pairs

    def update_redundant_noise(self, new_redundant_noise: Dict[str, torch.Tensor]):
        self.redundant_noise = new_redundant_noise

    def prepare_local_data(self, dataset, idxs):
        self.ldr_train = DataLoader(DatasetSplit(dataset, idxs),
                                    batch_size=self.args.local_bs,
                                    shuffle=True)

    # def local_train(self, net) -> Tuple[Dict, Dict, float]:
    #     net.train()
    #     optimizer = torch.optim.SGD(net.parameters(), lr=self.args.lr, momentum=self.args.momentum)
    #
    #     epoch_loss = []
    #     for _ in range(self.args.local_ep):
    #         batch_loss = []
    #         for images, labels in self.ldr_train:
    #             images, labels = images.to(self.args.device), labels.to(self.args.device)
    #             optimizer.zero_grad()
    #             outputs = net(images)
    #             loss = self.loss_func(outputs, labels)
    #             loss.backward()
    #             optimizer.step()
    #             batch_loss.append(loss.item())
    #         epoch_loss.append(sum(batch_loss) / len(batch_loss))
    #     avg_loss = sum(epoch_loss) / len(epoch_loss)
    #
    #     server_data = {"server1": {}, "server2": {}}
    #     broadcast_data = {"client_id": self.client_id, "layers": {}}
    #
    #     for name, param in net.named_parameters():
    #         # 使用u_i代替client_id生成掩码
    #         mask1 = torch.tensor(
    #             self.dpf.f(self.u_i + self.args.lambda_0),
    #             dtype=torch.float32
    #         ).to(self.args.device) / self.dpf.q
    #
    #         mask2 = torch.tensor(
    #             self.dpf.f(self.u_i + self.args.lambda_1),
    #             dtype=torch.float32
    #         ).to(self.args.device) / self.dpf.q
    #
    #         mask1 = mask1.expand_as(param.data)
    #         mask2 = mask2.expand_as(param.data)
    #
    #         perturbed_p1 = (param.data + mask1).detach().clone()
    #         perturbed_p2 = (param.data - mask2).detach().clone()
    #
    #         server_data["server1"][name] = perturbed_p1
    #         server_data["server2"][name] = perturbed_p2
    #
    #         h1 = self.hash_funcs[name](perturbed_p1)
    #         h2 = self.hash_funcs[name](perturbed_p2)
    #
    #         sig1 = self.crypto_utils.sign_data(
    #             self.private_key,
    #             f"{self.client_id}:{name}:{h1}".encode()
    #         )
    #         sig2 = self.crypto_utils.sign_data(
    #             self.private_key,
    #             f"{self.client_id}:{name}:{h2}".encode()
    #         )
    #
    #         broadcast_data["layers"][name] = {
    #             "h1": h1, "h2": h2,
    #             "sig1": sig1, "sig2": sig2
    #         }
    #
    #     return server_data, broadcast_data, avg_loss

    def local_training(self, net) -> Tuple[float, Dict[str, torch.Tensor]]:
        """执行本地训练，返回损失和原始参数"""
        net.train()
        optimizer = torch.optim.SGD(net.parameters(), lr=self.args.lr, momentum=self.args.momentum)

        epoch_loss = []
        for _ in range(self.args.local_ep):
            batch_loss = []
            for images, labels in self.ldr_train:
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                optimizer.zero_grad()
                outputs = net(images)
                loss = self.loss_func(outputs, labels)
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))

        # 获取训练后的参数
        trained_params = {name: param.data.clone() for name, param in net.named_parameters()}
        return sum(epoch_loss) / len(epoch_loss), trained_params

    def add_masks_to_params(self, params: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]]:
        """为参数添加掩码"""
        server_data = {"server1": {}, "server2": {}}

        for name, param in params.items():
            # 使用u_i代替client_id生成掩码
            mask1 = torch.tensor(
                self.dpf.f(self.u_i + self.args.lambda_0),
                dtype=torch.float32
            ).to(self.args.device) / self.dpf.q

            mask2 = torch.tensor(
                self.dpf.f(self.u_i + self.args.lambda_1),
                dtype=torch.float32
            ).to(self.args.device) / self.dpf.q

            mask1 = mask1.expand_as(param)
            mask2 = mask2.expand_as(param)

            # 添加归一化后的掩码
            perturbed_p1 = (param + mask1).detach().clone()
            perturbed_p2 = (param - mask2).detach().clone()

            # 关键修复：主动量化截断以消除浮点数舍入误差
            # 确保 Hash(sum(x)) == prod(Hash(x)) 成立
            scale = 1000.0
            perturbed_p1 = torch.round(perturbed_p1 * scale) / scale
            perturbed_p2 = torch.round(perturbed_p2 * scale) / scale

            server_data["server1"][name] = perturbed_p1
            server_data["server2"][name] = perturbed_p2

        return server_data

    def generate_verification_data(self, server_data: Dict[str, Dict[str, torch.Tensor]]) -> Dict:
        """生成验证数据"""
        broadcast_data = {"client_id": self.client_id, "layers": {}}

        for name in server_data["server1"]:
            h1 = self.hash_funcs[name](server_data["server1"][name])
            h2 = self.hash_funcs[name](server_data["server2"][name])

            sig1 = self.crypto_utils.sign_data(
                self.private_key,
                f"{self.client_id}:{name}:{h1}".encode()
            )
            sig2 = self.crypto_utils.sign_data(
                self.private_key,
                f"{self.client_id}:{name}:{h2}".encode()
            )

            broadcast_data["layers"][name] = {
                "h1": h1, "h2": h2,
                "sig1": sig1, "sig2": sig2
            }

        return broadcast_data

    # def verify_and_aggregate(self,
    #                          server1_data: Dict,
    #                          server2_data: Dict,
    #                          compensation_noise: Dict[str, torch.Tensor],
    #                          dropped_clients: List[int]) -> Dict[str, torch.Tensor]:
    #     if not self._verify_server_signatures(server1_data, server2_data):
    #         raise ValueError("服务器签名验证失败")
    #
    #     final_params = {}
    #     online_clients = server1_data['online_clients']
    #     device = server1_data['params'][next(iter(server1_data['params']))].device
    #
    #     for name in server1_data['params']:
    #         # 初始化补偿噪声（使用float32保持与模型参数一致）
    #         compensation = torch.zeros_like(server1_data['params'][name], dtype=torch.float32)
    #
    #         # 计算掉线客户端的掩码差（归一化到[0,1)）
    #         for client_id in dropped_clients:
    #             mask1_val = self.dpf.f(client_id + self.args.lambda_0) / self.dpf.q  # 归一化
    #             mask2_val = self.dpf.f(client_id + self.args.lambda_1) / self.dpf.q
    #
    #             mask_diff = torch.tensor(mask1_val - mask2_val,
    #                                      dtype=torch.float32).to(device)
    #             compensation += mask_diff.expand_as(compensation)
    #
    #         # 安全聚合（全部使用float32）
    #         agg = (server1_data['params'][name] +
    #                server2_data['params'][name] +
    #                compensation) / (2 * online_clients)
    #
    #         final_params[name] = agg
    #
    #     return final_params
    #
    # def _verify_server_signatures(self, server1_data: Dict, server2_data: Dict) -> bool:
    #     server1_id = len(self.public_keys) - 2
    #     server2_id = len(self.public_keys) - 1
    #
    #     try:
    #         # 验证服务器1的签名
    #         for layer_name, server1_param in server1_data['params'].items():
    #             h_server = self.hash_funcs[layer_name](server1_param)
    #             sig_data = f"{server1_id}:{layer_name}:{h_server}".encode()
    #             if not self.crypto_utils.verify_signature(
    #                     self.public_keys[server1_id],
    #                     sig_data,
    #                     server2_data['signatures'][layer_name]
    #             ):
    #                 print(f"Server {server1_id} layer {layer_name} signature verification failed")
    #                 return False
    #
    #         # 验证服务器2的签名
    #         for layer_name, server2_param in server2_data['params'].items():
    #             h_server = self.hash_funcs[layer_name](server2_param)
    #             sig_data = f"{server2_id}:{layer_name}:{h_server}".encode()
    #             if not self.crypto_utils.verify_signature(
    #                     self.public_keys[server2_id],
    #                     sig_data,
    #                     server1_data['signatures'][layer_name]
    #             ):
    #                 print(f"Server {server2_id} layer {layer_name} signature verification failed")
    #                 return False
    #
    #         return True
    #     except Exception as e:
    #         print(f"Signature verification error: {str(e)}")
    #         return False
    def verify_server_data(self, server1_data: Dict, server2_data: Dict) -> bool:
        """独立验证方法（原_verify_server_signatures）"""
        server1_id = len(self.public_keys) - 2
        server2_id = len(self.public_keys) - 1

        try:
            # 验证服务器1签名
            for layer_name, server1_param in server1_data['params'].items():
                h_server = self.hash_funcs[layer_name](server1_param)
                sig_data = f"{server1_id}:{layer_name}:{h_server}".encode()
                if not self.crypto_utils.verify_signature(
                        self.public_keys[server1_id],
                        sig_data,
                        server2_data['signatures'][layer_name]
                ):
                    print(f"Server {server1_id} layer {layer_name} 签名验证失败")
                    return False

            # 验证服务器2签名
            for layer_name, server2_param in server2_data['params'].items():
                h_server = self.hash_funcs[layer_name](server2_param)
                sig_data = f"{server2_id}:{layer_name}:{h_server}".encode()
                if not self.crypto_utils.verify_signature(
                        self.public_keys[server2_id],
                        sig_data,
                        server1_data['signatures'][layer_name]
                ):
                    print(f"Server {server2_id} layer {layer_name} 签名验证失败")
                    return False

            return True
        except Exception as e:
            print(f"签名验证异常: {str(e)}")
            return False

    def calculate_dropout_compensation(self,
                                       server_data: Dict,
                                       dropped_clients_info: Dict[int, Tuple[int, int]]) -> Dict[str, torch.Tensor]:
        """计算掉线客户端掩码，dropped_clients_info格式为 {client_id: (u_j1, u_j2)}"""
        device = server_data['params'][next(iter(server_data['params']))].device
        compensation = {}

        for name in server_data['params']:
            layer_comp = torch.zeros_like(server_data['params'][name], dtype=torch.float32).to(device)

            for client_id, (u_j1, u_j2) in dropped_clients_info.items():
                u_j = u_j1 + u_j2
                mask1_val = self.dpf.f(u_j + self.args.lambda_0) / self.dpf.q
                mask2_val = self.dpf.f(u_j + self.args.lambda_1) / self.dpf.q
                mask_diff = torch.tensor(mask1_val - mask2_val, dtype=torch.float32).to(device)
                layer_comp += mask_diff.expand_as(layer_comp)

            compensation[name] = layer_comp
        return compensation

    def aggregate_params(self,
                         server1_data: Dict,
                         server2_data: Dict,
                         compensation: Dict[str, torch.Tensor],
                         online_clients: int) -> Dict[str, torch.Tensor]:
        """独立聚合方法"""
        final_params = {}
        for name in server1_data['params']:
            agg = (server1_data['params'][name] +
                   server2_data['params'][name] +
                   compensation[name]) / (2 * online_clients)
            final_params[name] = agg
        return final_params

    # 原verify_and_aggregate方法改为调用三个子方法（保持兼容性）
    def verify_and_aggregate(self, server1_data, server2_data, compensation_noise, dropped_clients):
        if not self.verify_server_data(server1_data, server2_data):
            raise ValueError("服务器验证失败")

        compensation = self.calculate_dropout_compensation(server1_data, dropped_clients)
        return self.aggregate_params(server1_data, server2_data, compensation,
                                     server1_data['online_clients'])

