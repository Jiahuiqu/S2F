import os
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    confusion_matrix,
    cohen_kappa_score,
    accuracy_score,
    precision_score,
    recall_score,
)
from sklearn.decomposition import PCA
import sys
from torch_geometric.data import Data, Batch

# import faiss
from skimage.segmentation import slic
from scipy.sparse import coo_matrix


sys.path.append("./ERS/ERS")
from erspy import ers
from PPRL.generate_links import generate_links
import torch_geometric


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch_geometric.seed_everything(seed)

def get_superpixel(HSI, LiDAR, num):
    seg = ers()
    h, w, c = HSI.shape
    HSI = np.reshape(HSI, (h * w, c))
    pca = PCA(n_components=1)
    HSI = pca.fit_transform(HSI)
    HSI = np.reshape(HSI, (h, w))
    HSI_super = seg.ComputeSegmentation(HSI, num)
    LiDAR_super = seg.ComputeSegmentation(LiDAR, num)
    return HSI_super, LiDAR_super


def get_links(gt, path):
    x, y = np.where(gt != 0)
    data = np.concatenate((np.expand_dims(x, axis=1), np.expand_dims(y, 1)), axis=1)
    index = np.arange(0, len(data))
    data = np.concatenate((np.expand_dims(index, axis=1), data), axis=1)

    sym = ["index", "jingdu", "weidu"]
    sym = np.array(sym)
    sym = np.reshape(sym, [1, 3])
    data = np.concatenate((sym, data), axis=0)
    data = pd.DataFrame(data)
    data.to_csv(os.path.join(path, "data.csv"), index=False, header=False)
    generate_links(path)

def gaussian_low_pass_filter(image_shape, cutoff_freq, device="cpu"):
    H, W = image_shape
    u = torch.linspace(-0.5, 0.5, H, device=device).reshape(-1, 1)
    v = torch.linspace(-0.5, 0.5, W, device=device).reshape(1, -1)

    radius = torch.sqrt(u**2 + v**2)

    return torch.exp(-0.5 * (radius / cutoff_freq) ** 2)


def low_pass(data):
    device = data.device
    cutoff_ratio = 0.25
    if not hasattr(low_pass, "cache"):
        low_pass.cache = {}
    key = (data.shape[2:], cutoff_ratio, device)
    if key not in low_pass.cache:
        low_pass.cache[key] = gaussian_low_pass_filter(
            data.shape[2:], cutoff_ratio, device=device
        )
    mask = low_pass.cache[key]
    data_fre = torch.fft.fft2(data)
    data_fre = torch.fft.fftshift(data_fre)
    data_fre_low = data_fre * mask
    data_fre_low = torch.fft.ifftshift(data_fre_low)
    data_low = torch.fft.ifft2(data_fre_low).real
    data_high = data - data_low
    return data_low, data_high


def generate_matrix(super, links):
    super_j = super[links[:, 1]]
    weights = torch.ones((links.max() + 1, super.max() + 1), device=links.device)
    mask = torch.zeros_like(weights, dtype=torch.bool)
    rows = links[:, 0]
    cols = super_j
    weights[rows, cols] += 1
    mask[range(links.max() + 1), weights.argmax(dim=-1)] = True
    return mask


def infoNCE_loss(q, k, mask, temperature=0.07):
    sim = F.cosine_similarity(
        q.unsqueeze(1), k.unsqueeze(0), dim=-1
    )  # [batch_size, num_samples]

    sim = sim / temperature
    log_probs = F.log_softmax(sim, dim=-1)
    loss = -log_probs[mask].mean()

    return loss 

def loss_contrast(feature, sample, mask, index):
    q = F.normalize(feature, dim=1)
    k = F.normalize(sample, dim=1)
    mask = mask[index]
    return infoNCE_loss(q, k, mask)

def loss_reconstruction(recon, data):
    loss = F.mse_loss(recon, data)
    return loss

def loss_diff(feature_com, feature_pri):
    feature_com = F.normalize(feature_com, dim=1)
    feature_pri = F.normalize(feature_pri, dim=1)
    loss = torch.mean(feature_com.t() @ feature_pri).pow(2)
    return loss

def get_A_k(data, k):
    n, b = data.shape
    device = data.device
    if n == 1:
        return torch.empty((2, 0)).long().to(device)
    rel = pairwise_cosine_similarity(data, data)
    rel.fill_diagonal_(-1)
    if k < 1:
        rows, cols = torch.where(rel > k)
    else:
        _, topk_indices = torch.topk(rel, k, dim=1, largest=True)
        rows = torch.arange(n).repeat_interleave(k).to(device)
        cols = topk_indices.reshape(-1).to(device)

    A_k_data = torch.stack([rows, cols], dim=0)
    return A_k_data


def get_graph_list(feature, super, k):
    graph_list = []
    index_re = []
    for i in range(super.max() + 1):
        graph_node_feature = feature[super == i]
        index_re.append(torch.where(super == i)[0])
        graph_edge_index = get_A_k(
            graph_node_feature,
            k if graph_node_feature.shape[0] > k else graph_node_feature.shape[0] - 1,
        )
        graph_list.append(Data(x=graph_node_feature, edge_index=graph_edge_index))
    graph_list = Batch.from_data_list(graph_list)
    index_re = torch.cat(index_re)
    index_re = torch.argsort(index_re)
    return graph_list, index_re

def pairwise_cosine_similarity(a, b):
    a_norm = F.normalize(a, dim=1)
    b_norm = F.normalize(b, dim=1)
    return torch.matmul(a_norm, b_norm.T)

def compute_cross_attention_threshold(x_i, x_j, threshold=0.8):
    a = pairwise_cosine_similarity(x_i, x_j)
    row_mask = a >= threshold  
    col_mask = a >= threshold

    max_mask_row = a == torch.max(a, dim=1, keepdim=True).values
    max_mask_col = a == torch.max(a, dim=0, keepdim=True).values
    row_mask |= max_mask_row
    col_mask |= max_mask_col

    att_i = F.softmax(a.masked_fill(~row_mask, -float("inf")), dim=1) @ x_j
    att_j = F.softmax(a.masked_fill(~col_mask, -float("inf")), dim=0).T @ x_i

    return att_i, att_j

def batch_block_pair_attention(data, num):
    results = [None, None]
    x = data[:num]
    y = data[num:]
    attention_x, attention_y = compute_cross_attention_threshold(x, y)
    results[0] = attention_x
    results[1] = attention_y
    results = torch.cat(results, dim=0)
    return results


def analy(label, result):
    label = label.cpu().detach().numpy()
    result = result.cpu().detach().numpy()
    matrix = confusion_matrix(label, result)
    oa = accuracy_score(label, result)
    each_aa = recall_score(label, result, average=None, zero_division=0.0)
    each_aa = each_aa * 100
    each_aa = [round(i, 2) for i in each_aa]
    aa = recall_score(label, result, average="macro", zero_division=0.0)
    kappa = cohen_kappa_score(label, result)
    return round(oa * 100, 2), each_aa, round(aa * 100, 2), round(kappa * 100, 2)
