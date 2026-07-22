import torch.nn.functional as F
import torch
import torch.nn as nn
import utils
import torch
from torch_geometric.nn import MessagePassing, BatchNorm, GraphNorm
import torch_geometric.nn as gnn
import utils

import torch.utils.checkpoint
from torch import nn
from transformers.models.mamba.modeling_mamba import MambaRMSNorm

# FIXME
from transformers.models.mamba.modeling_mamba import causal_conv1d_fn, selective_scan_fn


class pathSSM(nn.Module):

    def __init__(
        self, hidden_size, state_size, kernel_size, intermediate_size, time_step_rank
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.ssm_state_size = state_size
        self.conv_kernel_size = kernel_size
        self.intermediate_size = intermediate_size
        self.time_step_rank = time_step_rank
        self.use_bias = False
        self.conv1d = nn.Conv1d(
            in_channels=self.intermediate_size,
            out_channels=self.intermediate_size,
            kernel_size=self.conv_kernel_size,
            groups=self.intermediate_size,
            padding=self.conv_kernel_size - 1,
        )

        self.act = nn.SiLU()
        self.activation = "silu"
        # projection of the input hidden states
        self.in_proj = nn.Linear(
            self.hidden_size, self.intermediate_size, bias=self.use_bias
        )
        # selective projection used to make dt, B and C input dependant
        self.x_proj = nn.Linear(
            self.intermediate_size,
            self.time_step_rank + self.ssm_state_size * 2,
            bias=False,
        )

        # time step projection (discretization)
        self.dt_proj = nn.Linear(self.time_step_rank, self.intermediate_size)
        
        self.linear_hid2 = nn.Linear(
            self.intermediate_size, 2 * self.intermediate_size, bias=True
        )

        # S4D real initialization. These are not discretized!
        # The core is to load them, compute the discrete states, then write the updated state. Keeps the memory bounded
        A = torch.arange(1, self.ssm_state_size + 1, dtype=torch.float32)[None, :]
        A = A.expand(self.intermediate_size, -1).contiguous()

        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.intermediate_size))

    def cuda_kernels_forward(self, hidden_states: torch.Tensor, gate):
        # 1. Gated MLP's linear projection
        # B,D,L->B,L,D
        hidden_states = hidden_states.transpose(1, 2)

        # B,L,D->B,D,L
        hidden_states = self.in_proj(hidden_states).transpose(1, 2)

        # 2. Convolution sequence transformation
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        # conv_weights_back = self.conv1d_back.weight.view(self.conv1d_back.weight.size(0), self.conv1d_back.weight.size(2))
        hidden_states = causal_conv1d_fn(
            hidden_states, conv_weights, self.conv1d.bias, activation=self.activation
        )

        # 3. State Space Model sequence transformation
        # 3.a. input varying initialization of time_step, B and C

        ssm_parameters = self.x_proj(hidden_states.transpose(1, 2))
        time_step, B, C = torch.split(
            ssm_parameters,
            [self.time_step_rank, self.ssm_state_size, self.ssm_state_size],
            dim=-1,
        )
        discrete_time_step = self.dt_proj.weight @ time_step.transpose(1, 2)

        A = -torch.exp(self.A_log.float())
        # 3.c perform the recurrence y ← SSM(A, B, C)(x)
        time_proj_bias = (
            self.dt_proj.bias if hasattr(self.dt_proj, "bias") else None
        )
        scan_outputs, ssm_state = selective_scan_fn(
            hidden_states,
            discrete_time_step,
            A,
            B.transpose(1, 2),
            C.transpose(1, 2),
            self.D.float(),
            gate,  # None,
            time_proj_bias,
            delta_softplus=True,
            return_last_state=True,
        )
        # 4. Final linear projection
        return scan_outputs

    def forward(self, hidden_states, gate):
        return self.cuda_kernels_forward(hidden_states, gate)


class SSM(nn.Module):

    def __init__(
        self,
        hidden_size,
        state_size=16,
        kernel_size=4,
        intermediate_size=64,
        time_step_rank=48,
    ):
        super(SSM, self).__init__()
        self.hidden_size = hidden_size
        self.ssm_state_size = state_size
        self.conv_kernel_size = kernel_size
        self.intermediate_size = intermediate_size
        self.time_step_rank = time_step_rank
        self.use_conv_bias = False
        self.use_bias = False
        self.norm = MambaRMSNorm(hidden_size, eps=1e-5)
        self.in_proj = nn.Linear(
            self.hidden_size, self.intermediate_size, bias=self.use_bias
        )
        self.act = nn.SiLU()
        self.path = pathSSM(
            hidden_size, state_size, kernel_size, intermediate_size, time_step_rank
        )
        self.path_back = pathSSM(
            hidden_size, state_size, kernel_size, intermediate_size, time_step_rank
        )

        self.out_proj = nn.Linear(
            self.intermediate_size, self.hidden_size, bias=self.use_bias
        )
        self.out_LN = nn.LayerNorm(self.intermediate_size)

    def cuda_kernels_forward(self, hidden_states: torch.Tensor):

        b, c, h, w = hidden_states.shape
        gate = hidden_states.flatten(2).transpose(1, 2)
        gate = self.in_proj(gate)
        gate == self.act(gate)
        gate = gate.transpose(1, 2)
        # B,L,D
        hidden_states = hidden_states.flatten(2).transpose(1, 2)
        # 对hidden_states进行正则化
        hidden_states = self.norm(hidden_states.to(dtype=self.norm.weight.dtype))
        # B,D,L
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states_back = hidden_states.flip(-1)
        gate_back = gate.flip(-1)
        scan_outputs = self.path(hidden_states, gate)
        scan_outputs_back = self.path_back(hidden_states_back, gate_back)
        scan_outputs = scan_outputs + scan_outputs_back.flip(-1)

        contextualized_states = self.out_proj(scan_outputs.transpose(1, 2))
        hidden_states = self.out_LN(contextualized_states).transpose(1, 2)
        hidden_states = hidden_states.view(b, c, h, w)

        return hidden_states

    def forward(self, hidden_states):
        return self.cuda_kernels_forward(hidden_states)


class ResBlk(nn.Module):
    def __init__(self, ch_in, ch_mid, ch_out, batch: bool):
        super(ResBlk, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels=ch_in, out_channels=ch_mid, kernel_size=1, stride=1, padding=0
        )

        self.bn1 = nn.Identity()
        self.bn2 = nn.Identity()
        if batch:
            self.bn1 = nn.BatchNorm2d(ch_mid)
            self.bn2 = nn.BatchNorm2d(ch_out)
        self.conv2 = nn.Conv2d(
            in_channels=ch_mid, out_channels=ch_out, kernel_size=3, stride=1, padding=1
        )

        self.extra = nn.Sequential()
        if ch_out != ch_in:
            self.extra = nn.Sequential(
                nn.Conv2d(ch_in, ch_out, kernel_size=1, stride=1)
            )

    def forward(self, x):
        out = F.leaky_relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.extra(x)
        out = F.leaky_relu(out)
        return out


class feature_extractor(nn.Module):
    def __init__(self, in_channels, channels, num_layers_com, num_layers_spe):
        super(feature_extractor, self).__init__()
        self.conv_pre = nn.Sequential(
            nn.Conv2d(in_channels, channels // 2, kernel_size=3, stride=1),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(),
            nn.Conv2d(channels // 2, channels, kernel_size=3, stride=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )

        self.num_layers_com = num_layers_com
        self.num_layers_spe = num_layers_spe
        self.pri = nn.ModuleList()
        self.com = nn.ModuleList()
        for _ in range(num_layers_com):
            self.com.append(SSM(hidden_size=channels))
            # self.com.append(ResBlk(ch_in=channels, ch_mid=channels, ch_out=channels, batch=True))
        for _ in range(num_layers_spe):
            self.pri.append(
                ResBlk(ch_in=channels, ch_mid=channels, ch_out=channels, batch=True)
            )

        self.recon = nn.Sequential(
            nn.ConvTranspose2d(channels * 2, channels, kernel_size=3, stride=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.ConvTranspose2d(channels, in_channels, kernel_size=3, stride=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
            nn.ConvTranspose2d(
                in_channels, in_channels, kernel_size=3, stride=1, padding=1
            ),
            nn.BatchNorm2d(in_channels),
        )

    def forward(self, x, flag):
        feature = self.conv_pre(x)
        feature_com, feature_pri = utils.low_pass(feature)
        for i in range(self.num_layers_com):
            feature_com = self.com[i](feature_com)
        for i in range(self.num_layers_spe):
            feature_pri = self.pri[i](feature_pri)
        if flag == "stage1":
            feature_recon = torch.cat([feature_com, feature_pri], dim=1)
            x_recon = self.recon(feature_recon)
            loss_recon = utils.loss_reconstruction(x_recon, x)
            feature_com = feature_com.flatten(2).mean(2)
            feature_pri = feature_pri.flatten(2).mean(2)
            loss_diff = utils.loss_diff(feature_com, feature_pri)
            loss = loss_recon + loss_diff
            return feature_com, loss
        elif flag == "stage2":
            loss = 0
            feature_com = feature_com.flatten(2).mean(2)
            feature_pri = feature_pri.flatten(2).mean(2)
            feature = torch.cat([feature_com, feature_pri], dim=1)
            return feature, loss

class SubGcn(nn.Module):
    def __init__(self, channels=32, num_layers=2):
        super().__init__()
        self.num_layers = num_layers
        self.gcn = nn.ModuleList()
        self.channels = channels
        self.out_channels = channels

        for _ in range(self.num_layers):
            self.gcn.append(
                nn.Sequential(
                    gnn.SAGEConv(self.out_channels, self.out_channels),
                    GraphNorm(self.out_channels),
                    nn.ReLU(),
                )
            )

    def forward(self, graph):
        x = graph.x
        for layer in self.gcn:
            x = layer[0](x, graph.edge_index)
            x = layer[1:](x)
        # super = gnn.global_mean_pool(x, graph.batch)
        return x


class GraphMatchingConvolution(MessagePassing):
    def __init__(self, in_channels, out_channels, aggr="add"):
        super(GraphMatchingConvolution, self).__init__(aggr=aggr)
        self.lin_node = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(),
            nn.Dropout(),
        )
        self.lin_message = nn.Sequential(
            nn.Linear(out_channels * 2, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(),
            nn.Dropout(),
        )
        self.lin_passing = nn.Sequential(
            nn.Linear(out_channels + in_channels * 2, in_channels),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(),
            nn.Dropout(),
        )

    def forward(self, x, edge_index, num1):
        x_transformed = self.lin_node(x)
        return self.propagate(
            edge_index, x=x_transformed, original_x=x, num1=num1
        )

    def message(self, edge_index_i, x_i, x_j, num1):
        x = torch.cat([x_i, x_j], dim=1)
        m = self.lin_message(x)
        return m

    def update(self, aggr_out, original_x, num1):
        attention_input = utils.batch_block_pair_attention(original_x, num1)
        aggr_out = self.lin_passing(
            torch.cat([original_x, aggr_out, attention_input], dim=1)
        )
        return aggr_out


class GraphAggregator(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GraphAggregator, self).__init__()
        self.lin = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(),
            nn.Dropout(),
        )
        self.lin_gate = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(),
            nn.Dropout(),
        )
        self.lin_final = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(),
            nn.Dropout(),
        )

    def forward(self, x):
        x_states = self.lin(x)
        x_gates = torch.sigmoid(self.lin_gate(x))
        x_states = x_states * x_gates
        x_states = self.lin_final(x_states)
        return x_states


class GraphMatchingNetwork(nn.Module):
    def __init__(self, channels=64, num_layers=2):
        super(GraphMatchingNetwork, self).__init__()
        self.in_channels = channels
        self.out_channels = channels
        self.num_layers = num_layers
        self.layers = nn.ModuleList()

        for _ in range(self.num_layers):
            self.layers.append(
                GraphMatchingConvolution(self.in_channels, self.out_channels)
            )
        self.aggregator = GraphAggregator(self.in_channels, self.in_channels)

    def compute_emb(self, feats, edge_index, num1):
        for i in range(self.num_layers):
            feats = self.layers[i](feats, edge_index, num1)
        # aggregator
        feats = self.aggregator(feats)
        return feats

    def forward(self, HSI, LiDAR):
        # computing the embedding
        feats = torch.cat([HSI.x, LiDAR.x], dim=0)
        edge_index = torch.cat(
            [HSI.edge_index, LiDAR.edge_index + HSI.edge_index.max() + 1], dim=1
        )
        emb = self.compute_emb(feats, edge_index, HSI.edge_index.max() + 1)
        return emb


class classifier(nn.Module):
    def __init__(self, channels=64, num_class=15):
        super(classifier, self).__init__()

        self.channels = channels * 2
        self.cls = nn.Sequential(
            nn.Linear(self.channels, self.channels // 2),
            nn.BatchNorm1d(self.channels // 2),
            nn.Linear(self.channels // 2, self.channels // 4),
            nn.BatchNorm1d(self.channels // 4),
            nn.Linear(self.channels // 4, num_class),
        )

    def forward(self, x1, x2):
        x = torch.cat([x1, x2], dim=1)
        outputs = self.cls(x)
        return outputs
