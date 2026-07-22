import os.path
import random

import numpy as np
import scipy.io as sio
import torch
import torch.utils
from sklearn import preprocessing
from torch.utils.data import TensorDataset
import pandas as pd
import utils
import scipy.io as sio


def print_data(gt, class_count):
    gt_reshape = np.reshape(gt, [-1])
    each = np.zeros(class_count)
    for i in range(class_count):
        idx = np.where(gt_reshape == i + 1)[-1]
        samplesCount = len(idx)
        each[i] = samplesCount
    print(each)


def get_dataset(opt):

    data_HSI = sio.loadmat(os.path.join(opt['path'], opt['HSI_data']))[opt['HSI_data_key']]
    data_LiDAR = sio.loadmat(os.path.join(opt['path'], opt['LiDAR_data']))[opt['LiDAR_data_key']]
    gt = sio.loadmat(os.path.join(opt['path'], opt['gt']))[opt['gt_key']]
    data_HSI, data_LiDAR = data_standard(data_HSI, data_LiDAR)
    # 超像素
    super_path=os.path.join(opt['path'], 'super')
    if not os.path.exists(super_path):
        os.makedirs(super_path, exist_ok=True)
    if not os.path.exists(os.path.join(super_path, 'super_HSI_{}.mat'.format(opt['super_num']))):
        HSI_super, LiDAR_super = utils.get_superpixel(data_HSI, data_LiDAR,opt['super_num'])
        sio.savemat(os.path.join(super_path,'super_HSI_{}.mat'.format(opt['super_num'])),{'labels': HSI_super})
        sio.savemat(os.path.join(super_path,'super_LiDAR_{}.mat'.format(opt['super_num'])),{'labels': LiDAR_super})
    else:
        HSI_super = sio.loadmat(os.path.join(super_path,'super_HSI_{}.mat'.format(opt['super_num'])))['labels']
        LiDAR_super=sio.loadmat(os.path.join(super_path,'super_LiDAR_{}.mat'.format(opt['super_num'])))['labels']
    # 隐私交集
    links_path=os.path.join(opt['path'], 'PPRL')
    if not os.path.exists(links_path):
        os.makedirs(links_path, exist_ok=True)
    if not os.path.exists(os.path.join(links_path, 'links.csv')):
        utils.get_links(gt, links_path)
    links=pd.read_csv(os.path.join(links_path, 'links.csv'))
    # 处理
    data_HSI = np.array(data_HSI)
    data_LiDAR = np.array(data_LiDAR)
    HSI_super = np.array(HSI_super).astype(np.int32)
    LiDAR_super = np.array(LiDAR_super).astype(np.int32)
    gt = np.array(gt).astype(np.int32)
    links = np.array(links).astype(np.int32)
    links = links[:, :2]
    return [data_HSI, data_LiDAR, HSI_super, LiDAR_super, gt, links]


def data_standard(data_HSI, data_LiDAR):
    height, width, bands = data_HSI.shape 

    data_HSI = np.reshape(data_HSI, [height * width, bands])  
    minMax = preprocessing.StandardScaler()
    data_HSI = minMax.fit_transform(data_HSI) 
    data_HSI = np.reshape(data_HSI, [height, width, bands])  

    data_LiDAR = np.reshape(data_LiDAR, [height * width, 1])  
    minMax = preprocessing.StandardScaler()
    data_LiDAR = minMax.fit_transform(data_LiDAR) 
    data_LiDAR = np.reshape(data_LiDAR, [height, width, 1])  
    return [data_HSI, data_LiDAR]


def data_partition(class_count, gt, train_ratio):
    train_rand_idx1 = np.array([]).astype('int64')
    train_rand_idx2 = np.array([]).astype('int64')
    height, width = gt.shape
    gt_reshape = np.reshape(gt, [-1])

    for i in range(class_count):
        idx = np.where(gt_reshape == i + 1)[-1]
        idx=idx.tolist()
        samplesCount = len(idx)
        num = np.ceil(samplesCount * train_ratio).astype('int32') if train_ratio < 1 else train_ratio
        real_train_samples_per_class = num if num < samplesCount else samplesCount
        rand_idx = random.sample(idx, real_train_samples_per_class)
        train_rand_idx1 = np.concatenate((train_rand_idx1, rand_idx), axis=0)
        rand_idx = random.sample(idx, real_train_samples_per_class)
        train_rand_idx2 = np.concatenate((train_rand_idx2, rand_idx), axis=0)

    train_data_index1 = train_rand_idx1
    train_data_index2 = train_rand_idx2

    train_samples_gt = np.zeros(gt_reshape.shape)
    train_samples_gt[train_data_index1] = gt_reshape[train_data_index1]
    train_label1 = np.reshape(train_samples_gt, [height, width])
    train_samples_gt=np.zeros(gt_reshape.shape)
    train_samples_gt[train_data_index2] = gt_reshape[train_data_index2]
    train_label2 = np.reshape(train_samples_gt, [height, width])

    return [train_label1, train_label2]


def getpatch(label, data, patchsize,device):
    pad_width = patchsize // 2
    data = np.pad(data, ((pad_width, pad_width), (pad_width, pad_width), (0, 0)), 'symmetric')
    bands = data.shape[2]
    [ind1, ind2] = np.where(label != 0)  
    Num = len(ind1)  
    Patch_data = np.empty((Num, bands, patchsize, patchsize), dtype='float32')
    ind3 = ind1 + pad_width 
    ind4 = ind2 + pad_width
    for i in range(len(ind1)):
        patch = data[(ind3[i] - pad_width):(ind3[i] + pad_width + 1),
                (ind4[i] - pad_width):(ind4[i] + pad_width + 1), :]
        patch = np.reshape(patch, (patchsize * patchsize, bands))
        patch = np.transpose(patch)
        patch = np.reshape(patch, (bands, patchsize, patchsize))
        Patch_data[i] = patch
    Patch_data = torch.from_numpy(Patch_data).to(device)
    return Patch_data


def generation_dataset(opt):
    device=opt['device']
    [data_HSI, data_LiDAR, HSI_super, LiDAR_super, gt, links] = get_dataset(opt)
    class_count = len(np.unique(gt)) - 1
    [train_label_HSI, train_label_LiDAR] = data_partition(class_count, gt, opt['train_ratio'])
    test_label = gt
    bands = data_HSI.shape[2]
    TrainPatch_HSI = getpatch(train_label_HSI, data_HSI, opt['patchsize'],device)
    TestPatch_HSI = getpatch(test_label, data_HSI, opt['patchsize'],device)
    print('Training size and testing size of HSI are:', TrainPatch_HSI.shape, 'and', TestPatch_HSI.shape)
    TrainPatch_LiDAR = getpatch(train_label_LiDAR, data_LiDAR, opt['patchsize'],device)
    TestPatch_LiDAR = getpatch(test_label, data_LiDAR, opt['patchsize'],device)
    print('Training size and testing size of LiDAR are:', TrainPatch_LiDAR.shape, 'and', TestPatch_LiDAR.shape)
    HSI_super = HSI_super[test_label != 0]
    LiDAR_super = LiDAR_super[test_label != 0]
    test_index = np.where(test_label.reshape(-1) != 0)[0]
    train_index = np.where(train_label_HSI.reshape(-1) != 0)[0]
    train_label_index_HSI = [np.where(test_index == i)[0] for i in train_index]
    train_index_HSI = np.array(train_label_index_HSI).reshape(-1)
    train_index=np.where(train_label_LiDAR.reshape(-1) != 0)[0]
    train_label_index_LiDAR = [np.where(test_index == i)[0] for i in train_index]
    train_index_LiDAR = np.array(train_label_index_LiDAR).reshape(-1)
    test_index = np.arange(len(test_index))
    train_label_HSI = train_label_HSI[train_label_HSI != 0]
    train_label_LiDAR = train_label_LiDAR[train_label_LiDAR != 0]
    test_label = test_label[test_label != 0]
    HSI_super_index = np.unique(HSI_super)
    LiDAR_super_index = np.unique(LiDAR_super)
    for i in HSI_super_index:
        HSI_super[HSI_super == i] = np.where(HSI_super_index == i)[0]
    for i in LiDAR_super_index:
        LiDAR_super[LiDAR_super == i] = np.where(LiDAR_super_index == i)[0]
    HSI_super = torch.from_numpy(HSI_super).to(device).long()
    LiDAR_super = torch.from_numpy(LiDAR_super).to(device).long()
    train_index_HSI = torch.from_numpy(train_index_HSI).to(device).long()
    train_index_LiDAR = torch.from_numpy(train_index_LiDAR).to(device).long()
    test_index = torch.from_numpy(test_index).to(device).long()
    links = torch.from_numpy(links).to(device).long()
    train_label_HSI = torch.from_numpy(train_label_HSI).to(device).long()
    train_label_LiDAR = torch.from_numpy(train_label_LiDAR).to(device).long()
    test_label = torch.from_numpy(test_label).to(device).long()
    train_label_HSI = train_label_HSI - 1
    train_label_LiDAR = train_label_LiDAR - 1
    test_label = test_label - 1
    train_data_HSI = TensorDataset(TrainPatch_HSI, train_label_HSI, train_index_HSI)
    train_data_LiDAR = TensorDataset(TrainPatch_LiDAR, train_label_LiDAR, train_index_LiDAR)
    test_data = TensorDataset(TestPatch_HSI, TestPatch_LiDAR, test_label, test_index)

    return train_data_HSI, train_data_LiDAR, test_data, HSI_super, LiDAR_super, links, class_count, bands, gt
