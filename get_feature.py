import numpy as np
from numpy.ma.core import asarray
from sympy import zeros
from torch.cuda import device

from torch.onnx.symbolic_opset11 import unsqueeze
from triton.language import tensor

from opengait.modeling.base_model import BaseModel
from opengait.utils import np2var

from opengait.utils.msg_manager import get_msg_mgr
from  utils import config_loader, ts2np, Odict, init_seeds
from modeling import models
import torch
import torch.nn as nn
import pickle
from torch.cuda.amp import autocast
from modeling.modules import SetBlockWrapper, HorizontalPoolingPyramid, PackSequenceWrapper, SeparateFCs, SeparateBNNecks, conv1x1, conv3x3, BasicBlock2D, BasicBlockP3D, BasicBlock3D
from einops import rearrange
import torch.nn.functional as F
import os

# def initialization(cfgs, training, log_to_file=True):
#     msg_mgr = get_msg_mgr()
#     # 初始化训练/测试配置参数
#     engine_cfg = cfgs['evaluator_cfg']
#     output_path = os.path.join('output/', cfgs['data_cfg']['dataset_name'],
#                                cfgs['model_cfg']['model'], engine_cfg['save_name'])
#     # 初始化日志管理器
#     if training:
#         msg_mgr.init_manager(output_path, log_to_file, engine_cfg['log_iter'],
#                              engine_cfg['restore_hint'] if isinstance(engine_cfg['restore_hint'], (int)) else 0)
#     else:
#         msg_mgr.init_logger(output_path, log_to_file)
#     msg_mgr.log_info(engine_cfg)
#     # seed = torch.distributed.get_rank()
#     seed = 0
#     init_seeds(seed)



# 将一组步态图片转化为pkl文件
def image2plk(img_path):
    pass

# 加载pkl步态数据
def load_plk(pkl_path):
    if pkl_path.endswith('.pkl'):
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        f.close()
    else:
        raise ValueError('only support for pkl file')
    data = torch.from_numpy(data)
    return data

# 将原始图片转化为
def deal_data(data):

    pass

def cutting(x, divsor=255.0):
    cutting = int(x.shape[-1] // 64) * 10
    if cutting != 0:
        x = x[..., cutting:-cutting]
        return x / divsor

# 步态特征提取模型
class DeepGaitV2(nn.Module):
    def __init__(self, cfgs):
        # self.msg_mgr = msg_mgr  # 保存 msg_mgr 实例
        super().__init__()

        # model_cfg = cfgs['model_cfg']
        self.network(cfgs)

    def network(self, cfg):
        mode = cfg['model_cfg']['Backbone']['mode']
        in_channels = cfg['model_cfg']['Backbone']['in_channels']
        layers = cfg['model_cfg']['Backbone']['layers']
        channels = cfg['model_cfg']['Backbone']['channels']

        strides = [
            [1,1],
            [2,2],
            [2,2],
            [1,1]
        ]
        # 初始输入特征通道数
        self.inplanes = channels[0]
        self.layer0 = SetBlockWrapper(nn.Sequential(
                conv3x3(in_channels, self.inplanes, 1),
                nn.BatchNorm2d(self.inplanes),
                nn.ReLU(inplace=True)
        ))
        self.layer1 = SetBlockWrapper(self.make_layer(BasicBlock2D, channels[0],strides[0], blocks_num=layers[0], mode=mode))
        self.layer2 = self.make_layer(BasicBlockP3D, channels[1], strides[1], blocks_num=layers[1], mode=mode)
        self.layer3 = self.make_layer(BasicBlockP3D, channels[2], strides[2], blocks_num=layers[2], mode=mode)
        self.layer4 = self.make_layer(BasicBlockP3D, channels[3], strides[3], blocks_num=layers[3], mode=mode)

        # self.layer2 = SetBlockWrapper(self.layer2)
        # self.layer3 = SetBlockWrapper(self.layer3)
        # self.layer4 = SetBlockWrapper(self.layer4)

        self.TP = PackSequenceWrapper(torch.max)
        self.FCs = SeparateFCs(16, channels[3], channels[2])
        self.HPP = HorizontalPoolingPyramid(bin_num=[16])
        self.BNNecks = SeparateBNNecks(16, channels[2], class_num=cfg['model_cfg']['SeparateBNNecks']['class_num'])


    def make_layer(self, block, planes, stride, blocks_num, mode):
        # 进行下采样
        if max(stride) > 1 or self.inplanes != planes * block.expansion:
            # 对二维图进行下采样卷积
            if mode == '2d':
                downsample = nn.Sequential(conv1x1(self.inplanes, planes * block.expansion, stride=stride),
                                           nn.BatchNorm2d(planes * block.expansion))
            if mode == 'p3d':
                downsample = nn.Sequential(
                    nn.Conv3d(self.inplanes, planes * block.expansion, kernel_size=[1, 1, 1], stride=[1, *stride],
                              padding=[0, 0, 0], bias=False), nn.BatchNorm3d(planes * block.expansion))
            else:
                raise TypeError('xxx')
        else:
            # 不进行采样
            downsample = lambda x: x
        # 构建层序列
        layers = [block(self.inplanes, planes, stride=stride, downsample=downsample)]
        self.inplanes = planes * block.expansion
        s = [1, 1] # 步伐
        for i in range(1, blocks_num):
            layers.append(
                block(self.inplanes, planes, stride=s)
            )
        return nn.Sequential(*layers)

    def forward(self, data):
         # data为每张剪影数据的RGB
        seqL = torch.tensor([[59]], device='cuda:0',dtype=torch.int32) # 有多少张剪影
        if len(data.size()) == 4:
            sil = data.unsqueeze(1)
        else:
            sil = data
            sil = sil.transpose(1,2).contiguous()

        assert sil.size(-1) in [44, 88] # 如果张量最后一个维度不是44或者88则报错


        del data
        out0 = self.layer0(sil)
        out1 = self.layer1(out0)
        out2 = self.layer2(out1)
        out3 = self.layer3(out2)
        out4 = self.layer4(out3)

        # 时序池化层
        outs = self.TP(out4, seqL, options={'dim':2})[0]
        #平均池化层
        feat = self.HPP(outs)
        #全连接层
        embed1 = self.FCs(feat) # 1.256.16
        #归一化层
        embed, logits = self.BNNecks(embed1) #执行self.BNNecks的forward方法

        retval = {
            'visual_summary': {
                'image/sil': rearrange(sil, 'n c s h w -> (n s) c h w'),
            },
            'inference_feat': {
                'embeddings': embed
            }
        }
        return retval


# 从pkl中获取步态特征
    def inference(model, pkl_path):
        # 获取图片数据
        data = load_plk(pkl_path)
        # 对步态数据预处理,将数据转化为剪影的tensor
        # data = deal_data(ori_data)
        # info_dict = Odict()
        with autocast(enabled=True):
            # 数据处理
            data = cutting(data)
            seq = np2var(np.asarray(data)).float()
            seq = seq.unsqueeze(0)
            seqL = torch.tensor(seq.size(1), device='cuda:0',dtype=torch.int32)
            if seq.size(1) != seqL:
                seqL_sum = int(seqL.sum().data.cpu().numpy())
                seq = [_[:, :seqL_sum]for _ in seq]
            # 提取图片特征
            retval = model.forward(seq)
            # 获得图片特征
            inference_feat = retval['inference_feat']
            del retval

        # for k, v in inference_feat.items():
        #     # 将tensor转化为np
        #     inference_feat[k] = ts2np(v)
        # info_dict.append(inference_feat) # 将特征添加到有序字典中

        return inference_feat['embeddings']

# 比较两个特征的相似度
def compare_feat(x, y, metric='euc'):
    # 将特征转化为tensor张量
    x = x.cuda()
    y = y.cuda()
    # L2归一化
    if metric == 'cos':
        x = F.normalize(x, p=2, dim=1) #(1, c, p)，分别为剪影图矩阵和序列长度,1为比较单个人的步态
        y = F.normalize(y, p=2, dim=1)
    # 获取步态的序列长度 （确保两者步态序列长度一致？）
    num_bin = x.size(2)
    dist = torch.zeros(1, 1).cuda()
    for i in range(num_bin):
        # 提取两个步态剪影的第i帧图的特征
        _x = x[:, :, i]
        _y = y[:, :, i]
        if metric == 'cos':
            dist += torch.matmul(_x, _y.transpose(0, 1))
        else:
            _dist = torch.sum(_x ** 2, 0).unsqueeze(1) + torch.sum(_y ** 2, 0).unsqueeze(0) - 2 * torch.matmul(_x, _y.transpose(0, 1))
            dist = torch.sqrt(F.relu(_dist))
    if metric == 'cos':
        similarity = (dist/num_bin).item()
    else:
        similarity = (dist/num_bin).mean()


    return  similarity

def start(cfgs):
    # msg_mgr = get_msg_mgr()
    model_cfg = cfgs['model_cfg'] # 模型参数配置
    # msg_mgr.log_info(model_cfg)
    Model = getattr(models, model_cfg['model']) # 获取模型类
    model = DeepGaitV2(cfgs) # 模型实例化
    model = model.cuda()
    # 来自于同一个人的train的pkl文件
    person1_pkl = '/file/OpenGait/grew_pkl/00001/01/79XJefi8/79XJefi8.pkl'
    person2_pkl = '/file/OpenGait/grew_pkl/12484train/00/2J86Zhb0/2J86Zhb0.pkl'
    model.eval()
    with torch.no_grad():
        feat1 = model.inference(person1_pkl)
        feat2 = model.inference(person2_pkl)


    # 使用欧式举例计算特征相似度
    result = compare_feat(feat1, feat2, metric='cos')
    print(result)



if __name__ == "__main__":
    # 获取配置文件
    config_path = '/file/OpenGait/configs/deepgaitv2/DeepGaitV2_grew.yaml'
    cfgs = config_loader(config_path)

    # training = False
    # initialization(cfgs, training)
    # start(cfgs, training)
    start(cfgs)
    torch.cuda.empty_cache()


