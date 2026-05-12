import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from opencood.models.fuse_modules.self_attn import ScaledDotProductAttention
from opencood.models.JSCC_modules.JSCC import JSCC 

class Communication(nn.Module):
    def __init__(self, args):
        super(Communication, self).__init__()
        # Threshold of objectiveness
        self.threshold = args['threshold']
        self.cr = args['cr'] # 0.005 压缩率
        if 'gaussian_smooth' in args:
            # Gaussian Smooth
            self.smooth = True
            kernel_size = args['gaussian_smooth']['k_size']
            c_sigma = args['gaussian_smooth']['c_sigma']
            self.gaussian_filter = nn.Conv2d(1, 1, kernel_size=kernel_size, stride=1, padding=(kernel_size - 1) // 2)
            self.init_gaussian_filter(kernel_size, c_sigma)
            self.gaussian_filter.requires_grad = False
        else:
            self.smooth = False

    def init_gaussian_filter(self, k_size=5, sigma=1.0):
        center = k_size // 2
        x, y = np.mgrid[0 - center: k_size - center, 0 - center: k_size - center]
        gaussian_kernel = 1 / (2 * np.pi * sigma) * np.exp(-(np.square(x) + np.square(y)) / (2 * np.square(sigma)))

        self.gaussian_filter.weight.data = torch.Tensor(gaussian_kernel).to(
            self.gaussian_filter.weight.device).unsqueeze(0).unsqueeze(0)
        self.gaussian_filter.bias.data.zero_()

    def forward(self, batch_confidence_maps, B):
        """
        Args:
            batch_confidence_maps: 4个batch, 每个batch下面的维度是torch.Size([cav = 2, anchor = 2, 48, 176])
            B: batch_size = 1
        """
        _, _, H, W = batch_confidence_maps[0].shape
 
        K = int(round(self.cr * 8448))
        K = max(0, min(K, 8448))
        communication_masks = []
        communication_rates = []
        indices_batch = [] # 提取的点的坐标
        for b in range(B):
            # 在 anchor 维度上, 选择最大值 (2, 1, 48, 176)
            ori_communication_maps, _ = batch_confidence_maps[b].sigmoid().max(dim=1, keepdim=True)
            # 高斯平滑, 过滤掉一些单个的高分数点
            communication_maps = self.gaussian_filter(ori_communication_maps)

            L = communication_maps.shape[0] # L = 2 or 1
            #assert L== 2, 'L !=2'

            # 找到通信图中值最大的 K 个元素的索引
            communication_maps = communication_maps.reshape(L, H * W) 
            _, indices = torch.topk(communication_maps, k=K, sorted=False) # [L = 2/1, K]
            communication_mask = torch.zeros_like(communication_maps).to(communication_maps.device)
            ones_fill = torch.ones(L, K, dtype=communication_maps.dtype, device=communication_maps.device)
            # 根据这些索引创建一个掩码，只有这 K 个位置为 1，其余位置为 0
            communication_mask = torch.scatter(communication_mask, -1, indices, ones_fill).reshape(L, 1, H, W)


            # Ego, #  有两张importance map, 第一张是ego自己的, ego不需要传输, 所以他一定是1
            communication_mask[0] = 1
            if L >= 2:
                communication_masks.append(communication_mask[1])


        if len(communication_masks) == 0:
                    communication_masks = torch.empty(
                        0, 1, H, W,
                        device=batch_confidence_maps[0].device,
                        dtype=batch_confidence_maps[0].dtype
                    )
        else:
            communication_masks = torch.cat(communication_masks, dim=0)

        return communication_masks, 1, 1

class AttentionFusion(nn.Module):
    def __init__(self, feature_dim):
        super(AttentionFusion, self).__init__()
        self.att = ScaledDotProductAttention(feature_dim)

    def forward(self, x):
        cav_num, C, H, W = x.shape
        x = x.view(cav_num, C, -1).permute(2, 0, 1)  # (H*W, cav_num, C), perform self attention on each pixel
        x = self.att(x, x, x)
        x = x.permute(1, 2, 0).view(cav_num, C, H, W)[0]  # C, W, H before
        return x


class Where2comm(nn.Module):
    def __init__(self, args):
        super(Where2comm, self).__init__()
        self.discrete_ratio = args['voxel_size'][0]
        self.downsample_rate = args['downsample_rate']
        self.fully = args['fully']
        if self.fully:
            print('constructing a fully connected communication graph')
        else:
            print('constructing a partially connected communication graph')
        self.multi_scale = args['multi_scale']
        self.enforce_two_cavs = args.get('enforce_two_cavs', False)
        self.perfect_transmission = args.get('perfect_transmission', False)
        self.fuse_modules = AttentionFusion(args['in_channels'])
        self.naive_communication = Communication(args['communication'])


        self.jscc = JSCC() # JSCC网络
        #self.MaskNetwork = MaskNetwork()
        

    def regroup(self, x, record_len):
        # 根据 record_len 中指定的长度将输入张量 x 分割成多个部分
        cum_sum_len = torch.cumsum(record_len, dim=0)
        split_x = torch.tensor_split(x, cum_sum_len[:-1].cpu())
        return split_x

    def truncate_scene_cavs(self, feature_groups, confidence_groups, record_len):
        truncated_features = []
        truncated_confidences = []
        truncated_record_len = []

        for feature_group, confidence_group, cav_count in zip(feature_groups, confidence_groups, record_len.tolist()):
            keep = min(int(cav_count), 2)
            truncated_features.append(feature_group[:keep])
            truncated_confidences.append(confidence_group[:keep])
            truncated_record_len.append(keep)

        truncated_record_len = record_len.new_tensor(truncated_record_len)
        return truncated_features, truncated_confidences, truncated_record_len

    def forward(self, x, psm_single, record_len, pairwise_t_matrix, snr):
        _, C, H, W = x.shape
        B = pairwise_t_matrix.shape[0] # B = 1 只用来提取batch信息,因为别的batch信息都是sum(n_cav)

        if self.enforce_two_cavs and not torch.all(record_len == 2):
            raise AssertionError(f'Expected all record_len to equal 2, got {record_len.tolist()}')

        # 1. Communication (1. mask the features 2. JSCC)

        # CAV 数据预处理
        # psm_single ([batch_size * max_cav, anchor_number = 2, W = 48, H = 176])通过record_len, 返回一个list,
        # list里面只有N个元素,就是N个batch, 每个的维度是torch.Size([1/2, 2, 48, 176]). 1 or 2
        batch_confidence_maps = self.regroup(psm_single, record_len)
        x = self.regroup(x, record_len)
        if self.enforce_two_cavs:
            truncated_record_len = record_len
        else:
            x, batch_confidence_maps, truncated_record_len = self.truncate_scene_cavs(
                x, batch_confidence_maps, record_len
            )
        CAV_datas = [] # 协作的CAV的data
        CAV_confidence_maps = [] # 协作的CAV的importance map
        # 提取出协作CAV的feature map and importance map. 这里用循环是因为有些CAV的数据是空的.
        for b in range(B): 
            if x[b].shape[0] == 1: # 只有ego的数据
                pass   
            else: 
                CAV_datas.append(x[b][1])
                CAV_confidence_maps.append(batch_confidence_maps[b][1])
        if len(CAV_datas) == 0:
            x_fuse = []
            for b in range(B):
                x_fuse.append(self.fuse_modules(x[b][0:1]))
            x_fuse = torch.stack(x_fuse)
            return x_fuse, torch.tensor(0.0, device=psm_single.device), None, None
        CAV_datas = torch.stack(CAV_datas, dim = 0) #([?B, 256, 48, 176 ]) 第一维度可能会小于batch, 因为有空的情况    
        CAV_confidence_maps = torch.stack(CAV_confidence_maps, dim = 0) #([?B, 2, 48, 176 ]) 

         
        communication_masks_batch, _, _ = self.naive_communication(batch_confidence_maps, B) # 原始的topK方案
        # 计算压缩率, 也就是传输的点数K/HW
        if communication_masks_batch.numel() == 0:
            communication_rates = torch.tensor(0.0, device=psm_single.device)
        else:
            communication_rates = (communication_masks_batch == 1).float().sum() / communication_masks_batch.numel() 
         

        low_B = communication_masks_batch.shape[0] #这里是low_B的原因是因为可能有协作的CAV的数据是空的
        communication_masks_batch = communication_masks_batch.reshape(low_B, 8448) #展平, torch.Size([low_B, 8448])
        
        indices_batch = [] # list, 每个btach的CAV的传输的点的坐标
        transmit_part_batch = [] #list, 每个batch的CAV传输的数据, K * 256
        # 找到值为 1 的元素的索引
        indices = torch.nonzero(communication_masks_batch == 1) #(K, 2: 批次索引和该批次内的元素索引)
        for b in range(low_B): # 按批次提取索引, 我们需要将索引按批次拆分，每个批次只保留该批次中值为 1 的元素的索引
            # 获取第 b 批次中值为 1 的元素的索引
            indice = indices[indices[:, 0] == b][:, 1] # torch.Size([K])
            #print(len(indice))
            transmit_data_8448 = CAV_datas[b].reshape(C, -1) # torch.Size([256, 8448])
            transmit_data_K = transmit_data_8448[:, indice] # 根据索引提取数据 (256, K)
            transmit_part_batch.append(transmit_data_K)
            indices_batch.append(indice)

        # Each retained scene has the same fixed K, so keep scene boundaries
        # as the batch dimension for batched JSCC.
        if len(transmit_part_batch) == 0:
            x_fuse = []
            for b in range(B):
                x_fuse.append(self.fuse_modules(x[b][0:1]))
            x_fuse = torch.stack(x_fuse)
            return x_fuse, torch.tensor(0.0, device=psm_single.device), None, None

        transmit_part_batch = torch.stack(transmit_part_batch, dim=0) # (low_B, 256, K)

        # 经过信道传输JSCC；perfect_transmission 用于评估无失真特征传输上界。
        if self.perfect_transmission or transmit_part_batch.shape[2] == 0:
            received_data_batch = transmit_part_batch
        else:
            snr_tensor = torch.tensor([[snr]], device=transmit_part_batch.device, dtype=transmit_part_batch.dtype)
            received_data_batch = self.jscc(transmit_part_batch, channel_type='awgn', snr=snr_tensor) 

        # 将小图根据index坐标还原回大图
        recovermap_CAV_data = []#放回到48*176尺寸的图
        for b in range(low_B):
            indices = indices_batch[b]
            data = received_data_batch[b] # (256,K)
            zero_matrix = torch.zeros(C, H*W, device= data.device)#, requires_grad=True)
            zero_matrix = zero_matrix.scatter(1, indices.unsqueeze(0).expand(C, -1), data)
            cav_matrix = zero_matrix.view(C, H, W)
            recovermap_CAV_data.append(cav_matrix)

        # 将ego数据和CAV数据拼接在一起
        x_list = []
        count = 0
        for b in range(B): # 提取每个batch里面需要传输的第二张图, 图里面的数据
            if x[b].shape[0] == 1: # 只有ego的数据
                x_list.append(x[b][0].unsqueeze(0)) # 只添加ego的data
            else: 
                x_list.append(x[b][0].unsqueeze(0)) # 只添加ego的data
                x_list.append(recovermap_CAV_data[count].unsqueeze(0))
                count += 1

        x = torch.cat(x_list, dim = 0) #把batch的数据拼接起来,恢复成最开始的x的shape ([batch*cav , 256, 48, 176])

        # 2. Split the features
        # 分割不同batch的特征图, 用于融合一个batch里的数据, 
        # x= (batch_size * max_cav, 256, 48, 176) ->  返回一个list,list里面只有B个元素/batch, 维度是 (max_cav = 1/2,  256, 48, 176)
        # split_x: [(L1, C, H, W), (L2, C, H, W), ...]
        # For example [[2, 256, 48, 176], [1, 256, 48, 176], ...]
        batch_node_features = self.regroup(x, truncated_record_len)

        # 3. Fusion
        # 使用AttentionFusion将ego car的特征图 和 协作的CAV的特征图进行融合
        # fuse_modules可以接受([cav_num = 1 or 2, C, H, W])
        x_fuse = []
        for b in range(B):
            neighbor_feature = batch_node_features[b]
            x_fuse.append(self.fuse_modules(neighbor_feature)) 
        x_fuse = torch.stack(x_fuse)



        return x_fuse, communication_rates, transmit_part_batch, received_data_batch
