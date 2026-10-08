import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling
import typing
from typing import Optional, Tuple, Union
from torch import Tensor
from torch.nn import Parameter
from torch_geometric.nn import GCNConv
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.utils.num_nodes import maybe_num_nodes
from torch_geometric.typing import Adj, NoneType, OptPairTensor, OptTensor, Size, SparseTensor, torch_sparse
from torch_geometric.utils import add_self_loops, is_torch_sparse_tensor, remove_self_loops, softmax, scatter
from torch_geometric.utils.sparse import set_sparse_value
if typing.TYPE_CHECKING:
    from typing import overload
else:
    from torch.jit import _overload_method as overload

class disentangle(nn.Module):
    def __init__(self, args):
        super(disentangle, self).__init__()
        self.factor_models = []
        for i in range(3):
            self.factor_models.append(GNN(args.nfeat, args.nhid, args.nemb, args.dropout, args.nlayer, args.heads).to(args.device))
        self.factor_models = nn.ModuleList(self.factor_models)

    def forward(self, X, edges, debias=False, edge_debias_weight=None):
        factors = []
        for i in range(3):
            factors.append(self.factor_models[i](X, edges, temp_control=True, debias=debias, edge_debias_weight=edge_debias_weight))
        return factors

class reconstruct(nn.Module):
    def __init__(self):
        super(reconstruct, self).__init__()

    def decoder(self, z, edge_index):
        src, dst = edge_index
        return torch.sigmoid((z[src] * z[dst]).sum(dim=-1))

    def forward(self, z, data, ratio=1):
        neg_edge_index = negative_sampling(data.edge_index, num_nodes=data.x.shape[0], num_neg_samples=int(data.edge_index.shape[1] * ratio), force_undirected=True)

        perm = torch.randperm(data.edge_index.shape[1])
        pos_sample_idx = perm[:int(data.edge_index.shape[1] * ratio)]
        pos_edge_index = data.edge_index[:, pos_sample_idx]

        out_pos = self.decoder(z, pos_edge_index)
        out_neg = self.decoder(z, neg_edge_index)

        pos_loss = F.binary_cross_entropy_with_logits(out_pos, torch.ones_like(out_pos))
        neg_loss = F.binary_cross_entropy_with_logits(out_neg, torch.zeros_like(out_neg))
        return pos_loss + neg_loss

class causal_align(nn.Module):
    def __init__(self, args):
        super(causal_align, self).__init__()
        self.args = args
        self.bottleneck = nn.Linear(in_features=args.nemb, out_features=16)
        if args.use_bottleneck:
            self.cluster_head = nn.Linear(in_features=16, out_features=args.nclass)
        else:
            self.cluster_head = nn.Linear(in_features=args.nemb, out_features=args.nclass)

    def forward(self, data_s, Ci_s, Ci_t, Ci_t_0, sample_idx_s, sample_idx_t, epoch, y_pl_t):
        # source cluster head
        y_s_view = data_s.y.argmax(1)[sample_idx_s].contiguous().view(-1, 1)
        sim_y_s = torch.eq(y_s_view, y_s_view.T).float()
        sim_y_s = (sim_y_s - 0.5) * 2.0

        Ci_s = Ci_s[sample_idx_s, :]
        if self.args.use_bottleneck:
            Ci_s_ = self.bottleneck(Ci_s)
        else:
            Ci_s_ = Ci_s
        cluster_pred_s = F.softmax(self.cluster_head(F.dropout(Ci_s_, p=0.5).detach()), dim=1)
        cluster_pred_s_row, cluster_pred_s_col = self.pair_enum(cluster_pred_s)
        bce_loss_s = self.compute_bce(cluster_pred_s_row, cluster_pred_s_col, sim_y_s.flatten())

        # target cluster head
        rank_sim_t = self.rank_sim(Ci_t_0.detach(), sample_idx_t)

        Ci_t = Ci_t[sample_idx_t, :]
        if self.args.use_bottleneck:
            Ci_t_ = self.bottleneck(Ci_t)
        else:
            Ci_t_ = Ci_t
        if epoch < self.args.back_cluster_start_epoch:
            cluster_pred_t = F.softmax(self.cluster_head(F.dropout(Ci_t_, p=0.5).detach()), dim=1)
        else:
            cluster_pred_t = F.softmax(self.cluster_head(F.dropout(Ci_t_, p=0.5)), dim=1)
        cluster_pred_t_row, cluster_pred_t_col = self.pair_enum(cluster_pred_t)
        bce_loss_t = self.compute_bce(cluster_pred_t_row, cluster_pred_t_col, rank_sim_t)

        if self.args.use_bce_pl_t and y_pl_t is not None and epoch >= self.args.back_cluster_start_epoch:
            y_pl_t = y_pl_t[sample_idx_t, :].detach()
            pl_idx_t = y_pl_t.sum(1) > 0
            y_pl_t_view = y_pl_t.argmax(1)[pl_idx_t].contiguous().view(-1, 1)
            sim_y_pl_t = torch.eq(y_pl_t_view, y_pl_t_view.T).float()
            sim_y_pl_t = (sim_y_pl_t - 0.5) * 2.0

            cluster_pred_t = F.softmax(self.cluster_head(F.dropout(Ci_t_, p=0.5).detach()), dim=1)
            cluster_pred_pl_t = cluster_pred_t[pl_idx_t]
            cluster_pred_pl_t_row, cluster_pred_pl_t_col = self.pair_enum(cluster_pred_pl_t)
            bce_loss_pl_t = self.compute_bce(cluster_pred_pl_t_row, cluster_pred_pl_t_col, sim_y_pl_t.flatten())
            return bce_loss_t + bce_loss_s + bce_loss_pl_t * 1e-1

        return bce_loss_t + bce_loss_s

    def rank_sim(self, z, sample_idx, dim_topk=5):
        # match top dimensions
        z = z[sample_idx, :]
        rank_idx = torch.argsort(z, dim=1, descending=True)
        rank_idx1, rank_idx2 = self.pair_enum(rank_idx)
        rank_idx1, rank_idx2 = rank_idx1[:, :dim_topk], rank_idx2[:, :dim_topk]
        rank_idx1, _ = torch.sort(rank_idx1, dim=1)
        rank_idx2, _ = torch.sort(rank_idx2, dim=1)
        rank_diff = rank_idx1 - rank_idx2
        rank_diff = torch.sum(torch.abs(rank_diff), dim=1)
        target_ulb = torch.ones_like(rank_diff).float().to(self.args.device)
        target_ulb[rank_diff > 0] = -1
        return target_ulb

    def pair_enum(self, x):
        x1 = x.repeat(x.size(0), 1)
        x2 = x.repeat(1, x.size(0)).view(-1, x.size(1))
        return x1, x2

    def compute_bce(self, prob1, prob2, simi):
        eps = 1e-7
        P = prob1.mul_(prob2)
        P = P.sum(1)
        P.mul_(simi).add_(simi.eq(-1).type_as(P))
        neglogP = -P.add_(eps).log_()
        return neglogP.mean()

class DiffLoss(nn.Module):
    def __init__(self, sample_size=1000):
        super(DiffLoss, self).__init__()
        self.sample_size = sample_size

    def rbf_kernel(self, X):
        # Compute squared euclidean distance: ||x - y||^2 = ||x||^2 + ||y||^2 - 2x^Ty
        X_sq = torch.sum(X ** 2, dim=1, keepdim=True)
        dist_sq = X_sq + X_sq.t() - 2 * torch.matmul(X, X.t())

        # Median heuristic for the bandwidth
        median_dist = torch.median(dist_sq.detach())
        sigma_sq = torch.clamp(median_dist, min=1e-4)

        return torch.exp(-dist_sq / (2 * sigma_sq))

    def forward(self, input1, input2):
        # Randomly sub-sample nodes to prevent OOM on large graphs
        n = input1.size(0)
        if n > self.sample_size:
            perm = torch.randperm(n, device=input1.device)[:self.sample_size]
            input1 = input1[perm]
            input2 = input2[perm]
            n = self.sample_size

        # Compute Gram matrices
        K = self.rbf_kernel(input1)
        L = self.rbf_kernel(input2)

        # Centering matrix H = I - 1/n * (1 1^T)
        H = torch.eye(n, device=input1.device) - (1.0 / n) * torch.ones((n, n), device=input1.device)

        # Center the Gram matrices: Kc = H K H
        Kc = torch.matmul(torch.matmul(H, K), H)
        Lc = torch.matmul(torch.matmul(H, L), H)

        # HSIC = 1 / (n-1)^2 * Tr(Kc * Lc)
        hsic = torch.trace(torch.matmul(Kc, Lc)) / ((n - 1) ** 2)

        return hsic

class SlicedWasserstein(nn.Module):
    def __init__(self, num_projections=50):
        super(SlicedWasserstein, self).__init__()
        self.num_projections = num_projections

    def forward(self, x1, x2, x2_weight):
        dim = x1.size(1)
        device = x1.device

        projections = torch.randn(dim, self.num_projections, device=device)
        projections = projections / torch.norm(projections, p=2, dim=0, keepdim=True)

        x1_proj = torch.matmul(x1, projections)
        x2_proj = torch.matmul(x2, projections)

        x2_proj = x2_proj * x2_weight.unsqueeze(1)

        x1_sorted, _ = torch.sort(x1_proj, dim=0)
        x2_sorted, _ = torch.sort(x2_proj, dim=0)

        if x1_sorted.size(0) != x2_sorted.size(0):
            x1_sorted_seq = x1_sorted.t().unsqueeze(0)
            x2_sorted_seq = x2_sorted.t().unsqueeze(0)

            target_size = max(x1_sorted.size(0), x2_sorted.size(0))
            x1_interp = F.interpolate(x1_sorted_seq, size=target_size, mode='linear', align_corners=True).squeeze(0).t()
            x2_interp = F.interpolate(x2_sorted_seq, size=target_size, mode='linear', align_corners=True).squeeze(0).t()
        else:
            x1_interp, x2_interp = x1_sorted, x2_sorted

        return torch.mean((x1_interp - x2_interp) ** 2)

class GNN(nn.Module):
    def __init__(self, nfeat, nhid, nemb, dropout, nlayers, heads):
        super(GNN, self).__init__()
        self.dropout = dropout
        self.gc = []
        self.temp = []

        if nlayers == 1:
            self.gc.append(Modified_GNNConv(nfeat, nemb))
            self.temp.append(nn.Parameter(torch.ones(nemb)))
        elif nlayers > 1:
            self.gc.append(Modified_GNNConv(nfeat, nhid, heads=heads, dropout=self.dropout))
            self.temp.append(nn.Parameter(torch.ones(nhid)))
            for i in range(1, nlayers-1):
                self.gc.append(Modified_GNNConv(nhid * heads, nhid, heads=heads, dropout=self.dropout))
                self.temp.append(nn.Parameter(torch.ones(nhid)))
            self.gc.append(Modified_GNNConv(nhid * heads, nemb, heads=1, concat=False, dropout=self.dropout))
            self.temp.append(nn.Parameter(torch.ones(nemb)))
        self.gc = nn.ModuleList(self.gc)
        self.temp = nn.ParameterList(self.temp)

    def forward(self, x, edges, temp_control, debias, edge_debias_weight):
        if not temp_control:
            for i in range(len(self.gc)-1):
                x = F.relu(self.gc[i](x, edges, temp=None, debias=debias, edge_debias_weight=edge_debias_weight))
                x = F.dropout(x, self.dropout, training=self.training)
            x = self.gc[-1](x, edges, temp=None, debias=debias, edge_debias_weight=edge_debias_weight) # no relu or normalization
            return x

        else:
            for i in range(len(self.gc)-1):
                x = F.relu(self.gc[i](x, edges, temp=self.temp[i], debias=debias, edge_debias_weight=edge_debias_weight))
                x = F.dropout(x, self.dropout, training=self.training)
            x = self.gc[-1](x, edges, temp=self.temp[-1], debias=debias, edge_debias_weight=edge_debias_weight) # no relu or normalization
            return x

# Modified from https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/nn/conv/gat_conv.html#GATConv
class Modified_GNNConv(MessagePassing):
    def __init__(
        self,
        in_channels: Union[int, Tuple[int, int]],
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.0,
        add_self_loops: bool = True,
        edge_dim: Optional[int] = None,
        fill_value: Union[float, Tensor, str] = 'mean',
        bias: bool = True,
        residual: bool = False,
        **kwargs,
    ):
        kwargs.setdefault('aggr', 'add')
        super().__init__(node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        self.edge_dim = edge_dim
        self.fill_value = fill_value
        self.residual = residual

        self.lin = self.lin_src = self.lin_dst = None
        if isinstance(in_channels, int):
            self.lin = Linear(in_channels, heads * out_channels, bias=False,
                              weight_initializer='glorot')
        else:
            self.lin_src = Linear(in_channels[0], heads * out_channels, False,
                                  weight_initializer='glorot')
            self.lin_dst = Linear(in_channels[1], heads * out_channels, False,
                                  weight_initializer='glorot')

        # The learnable parameters to compute attention coefficients:
        self.att_src = Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = Parameter(torch.empty(1, heads, out_channels))

        if edge_dim is not None:
            self.lin_edge = Linear(edge_dim, heads * out_channels, bias=False,
                                   weight_initializer='glorot')
            self.att_edge = Parameter(torch.empty(1, heads, out_channels))
        else:
            self.lin_edge = None
            self.register_parameter('att_edge', None)

        # The number of output channels:
        total_out_channels = out_channels * (heads if concat else 1)

        if residual:
            self.res = Linear(
                in_channels
                if isinstance(in_channels, int) else in_channels[1],
                total_out_channels,
                bias=False,
                weight_initializer='glorot',
            )
        else:
            self.register_parameter('res', None)

        if bias:
            self.bias = Parameter(torch.empty(total_out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        if self.lin is not None:
            self.lin.reset_parameters()
        if self.lin_src is not None:
            self.lin_src.reset_parameters()
        if self.lin_dst is not None:
            self.lin_dst.reset_parameters()
        if self.lin_edge is not None:
            self.lin_edge.reset_parameters()
        if self.res is not None:
            self.res.reset_parameters()
        glorot(self.att_src)
        glorot(self.att_dst)
        glorot(self.att_edge)
        zeros(self.bias)

    @overload
    def forward(
        self,
        x: Union[Tensor, OptPairTensor],
        edge_index: Adj,
        edge_attr: OptTensor = None,
        size: Size = None,
        return_attention_weights: NoneType = None,
    ) -> Tensor:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, OptPairTensor],
        edge_index: Tensor,
        edge_attr: OptTensor = None,
        size: Size = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        pass

    @overload
    def forward(  # noqa: F811
        self,
        x: Union[Tensor, OptPairTensor],
        edge_index: SparseTensor,
        edge_attr: OptTensor = None,
        size: Size = None,
        return_attention_weights: bool = None,
    ) -> Tuple[Tensor, SparseTensor]:
        pass

    def forward(  # noqa: F811
        self,
        x: Union[Tensor, OptPairTensor],
        edge_index: Adj,
        edge_attr: OptTensor = None,
        size: Size = None,
        return_attention_weights: Optional[bool] = None,
        temp: OptTensor = None,
        debias = False,
        edge_debias_weight = None,
    ) -> Union[
            Tensor,
            Tuple[Tensor, Tuple[Tensor, Tensor]],
            Tuple[Tensor, SparseTensor],
    ]:
        H, C = self.heads, self.out_channels

        res: Optional[Tensor] = None

        # We first transform the input node features. If a tuple is passed, we
        # transform source and target node features via separate weights:
        if isinstance(x, Tensor):
            assert x.dim() == 2, "Static graphs not supported in 'GATConv'"

            if self.res is not None:
                res = self.res(x)

            if self.lin is not None:
                x_src = x_dst = self.lin(x).view(-1, H, C)
            else:
                assert self.lin_src is not None and self.lin_dst is not None
                x_src = self.lin_src(x).view(-1, H, C)
                x_dst = self.lin_dst(x).view(-1, H, C)

        else:  # Tuple of source and target node features:
            x_src, x_dst = x
            assert x_src.dim() == 2, "Static graphs not supported in 'GATConv'"

            if x_dst is not None and self.res is not None:
                res = self.res(x_dst)

            if self.lin is not None:
                x_src = self.lin(x_src).view(-1, H, C)
                if x_dst is not None:
                    x_dst = self.lin(x_dst).view(-1, H, C)
            else:
                assert self.lin_src is not None and self.lin_dst is not None

                x_src = self.lin_src(x_src).view(-1, H, C)
                if x_dst is not None:
                    x_dst = self.lin_dst(x_dst).view(-1, H, C)

        x = (x_src, x_dst)

        # Next, we compute node-level attention coefficients, both for source
        # and target nodes (if present):
        alpha_src = (x_src * self.att_src).sum(dim=-1)
        alpha_dst = None if x_dst is None else (x_dst * self.att_dst).sum(-1)
        alpha = (alpha_src, alpha_dst)

        if self.add_self_loops:
            if isinstance(edge_index, Tensor):
                num_nodes = x_src.size(0)
                if x_dst is not None:
                    num_nodes = min(num_nodes, x_dst.size(0))
                num_nodes = min(size) if size is not None else num_nodes
                edge_index, edge_attr = remove_self_loops(
                    edge_index, edge_attr)
                edge_index, edge_attr = add_self_loops(
                    edge_index, edge_attr, fill_value=self.fill_value,
                    num_nodes=num_nodes)
            elif isinstance(edge_index, SparseTensor):
                if self.edge_dim is None:
                    edge_index = torch_sparse.set_diag(edge_index)
                else:
                    raise NotImplementedError(
                        "The usage of 'edge_attr' and 'add_self_loops' "
                        "simultaneously is currently not yet supported for "
                        "'edge_index' in a 'SparseTensor' form")

        # edge_updater_type: (alpha: OptPairTensor, edge_attr: OptTensor)
        alpha = self.edge_updater(edge_index, alpha=alpha, edge_attr=edge_attr,
                                  size=size)

        if not debias:
            # propagate_type: (x: OptPairTensor, alpha: Tensor)
            out = self.propagate(edge_index, x=x, alpha=alpha, size=size, temp=temp)
        else:
            out = self.propagate(edge_index, x=x, alpha=alpha, size=size, temp=temp, edge_debias_weight=edge_debias_weight)

        if self.concat:
            out = out.view(-1, self.heads * self.out_channels)
        else:
            out = out.mean(dim=1)

        if res is not None:
            out = out + res

        if self.bias is not None:
            out = out + self.bias

        if isinstance(return_attention_weights, bool):
            if isinstance(edge_index, Tensor):
                if is_torch_sparse_tensor(edge_index):
                    # TODO TorchScript requires to return a tuple
                    adj = set_sparse_value(edge_index, alpha)
                    return out, (adj, alpha)
                else:
                    return out, (edge_index, alpha)
            elif isinstance(edge_index, SparseTensor):
                return out, edge_index.set_value(alpha, layout='coo')
        else:
            return out

    def edge_update(self, alpha_j: Tensor, alpha_i: OptTensor,
                    edge_attr: OptTensor, index: Tensor, ptr: OptTensor,
                    dim_size: Optional[int]) -> Tensor:
        # Given edge-level attention coefficients for source and target nodes,
        # we simply need to sum them up to "emulate" concatenation:
        alpha = alpha_j if alpha_i is None else alpha_j + alpha_i
        if index.numel() == 0:
            return alpha
        if edge_attr is not None and self.lin_edge is not None:
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.view(-1, 1)
            edge_attr = self.lin_edge(edge_attr)
            edge_attr = edge_attr.view(-1, self.heads, self.out_channels)
            alpha_edge = (edge_attr * self.att_edge).sum(dim=-1)
            alpha = alpha + alpha_edge

        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, index, ptr, dim_size)
        return alpha

    def message(self, x_j: Tensor, alpha: Tensor, edge_index: Tensor, temp=None, edge_debias_weight=None, dim=0, temp_scale=5, temp_lim=3, eps=1e-16) -> Tensor:
        if temp is None:
            return alpha.unsqueeze(-1) * x_j

        else:
            index = edge_index[1,:]
            N = maybe_num_nodes(index, None)
            alpha = alpha.unsqueeze(-1).repeat(1, 1, x_j.shape[-1])
            alpha_scaled = alpha / (torch.sigmoid(temp * temp_scale) * temp_lim + 1e-1)

            # Stable softmax for each feature
            alpha_scaled_max = scatter(alpha_scaled.detach(), index, dim, dim_size=N, reduce='max')
            alpha_scaled_new = alpha_scaled - alpha_scaled_max.index_select(dim, index)
            alpha_scaled_new = alpha_scaled_new.exp()
            sum = scatter(alpha_scaled_new, index, dim, dim_size=N, reduce='sum') + eps
            sum = sum.index_select(dim, index)

            if edge_debias_weight is None:
                return alpha_scaled_new / sum * x_j
            else:
                return alpha_scaled_new * edge_debias_weight.unsqueeze(1).unsqueeze(1) / sum * x_j

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, heads={self.heads})')