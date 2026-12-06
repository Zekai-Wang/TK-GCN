#!/usr/bin/env python
# coding: utf-8


import os
import torch
import numpy as np
import scipy.io
import pickle
import numbers
import itertools
import torch.nn.init as weight_init
import torch_geometric 
import networkx as nx

from torch import nn
from torch.nn import functional as F
from torch.autograd import Variable
from torchdiffeq import odeint, odeint_adjoint

from torch_geometric.nn.inits import uniform
from torch_geometric.data import Batch
from torch_spline_conv import spline_basis, spline_weighting
from torch.optim.lr_scheduler import ExponentialLR

from torch.utils.data import DataLoader as DataLoader
from torch.utils.data.dataset import Dataset as Dataset2

from abc import abstractmethod
from scipy.io import loadmat
from typing import Tuple, List, Dict

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



# Class for spatial convolution operation

Tensor = torch.Tensor

class Spline(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 dim,
                 kernel_size,
                 is_open_spline=True,
                 degree=1,
                 norm=True,
                 root_weight=True,
                 bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.degree = degree
        self.norm = norm

        kernel_size = torch.tensor(repeat(kernel_size, dim), dtype=torch.long)
        self.register_buffer('kernel_size', kernel_size)

        is_open_spline = repeat(is_open_spline, dim)
        is_open_spline = torch.tensor(is_open_spline, dtype=torch.uint8)
        self.register_buffer('is_open_spline', is_open_spline)

        K = kernel_size.prod().item()
        self.weight = nn.Parameter(torch.Tensor(K, in_channels, out_channels))

        if root_weight:
            self.root = nn.Parameter(torch.Tensor(in_channels, out_channels))
        else:
            self.register_parameter('root', None)

        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
 
        self.reset_parameters()
    
    def reset_parameters(self):
        size = self.in_channels * self.weight.size(0)
        uniform(size, self.weight)
        uniform(size, self.root)
        uniform(size, self.bias)

    def forward(self, x, edge_index, pseudo):
        if edge_index.numel() == 0:
            out = torch.mm(x, self.root)
            out = out + self.bias
            return out

        x = x.unsqueeze(-1) if x.dim() == 1 else x
        pseudo = pseudo.unsqueeze(-1) if pseudo.dim() == 1 else pseudo

        row, col = edge_index
        n, m_out = x.size(0), self.weight.size(2)

        # Weight each node.
        basis, weight_index = spline_basis(pseudo, self._buffers['kernel_size'],
                                                self._buffers['is_open_spline'], self.degree)
        weight_index = weight_index.detach()
        out = spline_weighting(x[col], self.weight, basis, weight_index)

        # Convert e x m_out to n x m_out features.
        row_expand = row.unsqueeze(-1).expand_as(out)
        out = x.new_zeros((n, m_out)).scatter_add_(0, row_expand, out)

        # Normalize out by node degree (if wished).
        if self.norm:
            deg = node_degree(row, n, out.dtype, out.device)
            out = out / deg.unsqueeze(-1).clamp(min=1)

        # Weight root node separately (if wished).
        if self.root is not None:
            out = out + torch.mm(x, self.root)

        # Add bias (if wished).
        if self.bias is not None:
            out = out + self.bias

        return out

class Spatial_Block(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 dim,
                 kernel_size,
                 stride=1,
                 padding=0,
                 is_open_spline=True,
                 degree=1,
                 norm=True,
                 root_weight=True,
                 bias=True,
                 sample_rate=None):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.sample_rate = sample_rate

        self.glayer = Spline(in_channels=in_channels, out_channels=out_channels, 
                             dim=dim, kernel_size=kernel_size[0], norm=False)

        self.residual = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=(stride, 1)
            ),
            nn.ELU(inplace=True)
        )
    
    def forward(self, x, edge_index, edge_attr):
        N, V, C, T = x.shape
        x = x.permute(0, 2, 3, 1).contiguous() # result shape: N, C, T, V
        res = self.residual(x)                 # result shape: N, C, T, V
        x = x.permute(0, 3, 1, 2).contiguous() # result shape: N, V, C, T

        x = x.permute(3, 0, 1, 2).contiguous() # result shape: T, N, V, C
        x = x.view(-1, C)                      # result shape: T*N*V, C
        edge_index, edge_attr = expand(N, V, T, edge_index, edge_attr, self.sample_rate)
        x = F.elu(self.glayer(x, edge_index, edge_attr), inplace=True)
        x = x.view(T, N, V, -1) # result shape: T, N, V, C
        x = x.permute(1, 3, 0, 2).contiguous() # result shape: N, C, T, V

        x = x + res
        x = F.elu(x, inplace=True)
        x = x.permute(0, 3, 1, 2).contiguous() # # result shape: N, V, C, T

        return x


# Encoder-Decoder Architecture for GCN 

class Encoder(nn.Module):
    def __init__(self, num_filters, latent_f_dim):
        super().__init__()
        self.nf = num_filters
        self.latent_f_dim = latent_f_dim

        self.conv1 = Spatial_Block(self.nf[0], self.nf[1], dim=3, kernel_size=(3, 1), norm=False)
        self.conv2 = Spatial_Block(self.nf[1], self.nf[2], dim=3, kernel_size=(3, 1), norm=False)
        #self.conv3 = Spatial_Block(self.nf[2], self.nf[3], dim=3, kernel_size=(3, 1), norm=False)
        # self.conv4 = Spatial_Block(self.nf[3], self.nf[4], dim=3, kernel_size=(3, 1), norm=False)
        # self.conv5 = Spatial_Block(self.nf[4], self.nf[5], dim=3, kernel_size=(3, 1), norm=False)
        # self.conv6 = Spatial_Block(self.nf[5], self.nf[6], dim=3, kernel_size=(3, 1), norm=False)

        self.fce1 = nn.Conv2d(self.nf[2], self.nf[3], 1)
        self.fce2 = nn.Conv2d(self.nf[3], latent_f_dim, 1)

        self.bg = dict()
        self.bg1 = dict()
        self.bg2 = dict()
        #self.bg3 = dict()
        # self.bg4 = dict()
        # self.bg5 = dict()


        self.P1 = dict()
        self.P2 = dict()
        #self.P3 = dict()
        # self.P4 = dict()
        # self.P5 = dict()
        # self.P6 = dict()

    
    def setup(self, heart_name, params):
        self.bg[heart_name] = params["bg"]
        self.bg1[heart_name] = params["bg1"]
        self.bg2[heart_name] = params["bg2"]
        #self.bg3[heart_name] = params["bg3"]
        # self.bg4[heart_name] = params["bg4"]
        # self.bg5[heart_name] = params["bg5"]

        self.P1[heart_name] = params["P1"]
        self.P2[heart_name] = params["P2"]
        #self.P3[heart_name] = params["P3"]
        # self.P4[heart_name] = params["P4"]
        # self.P5[heart_name] = params["P5"]
        # self.P6[heart_name] = params["P6"]

    def forward(self, x, heart_name):
        batch_size = x.shape[0]
        # layer 1 (graph setup, conv, nonlinear, pool)
        x, edge_index, edge_attr = \
            x.view(batch_size, -1, self.nf[0], 1), self.bg[heart_name].edge_index.repeat(1, batch_size), self.bg[heart_name].edge_attr.repeat(batch_size, 1)
        x = self.conv1(x, edge_index, edge_attr)
        x = x.view(batch_size, -1, self.nf[1])
        x = torch.matmul(self.P1[heart_name], x)
        
        # layer 2
        x, edge_index, edge_attr = \
            x.view(batch_size, -1, self.nf[1], 1), self.bg1[heart_name].edge_index.repeat(1, batch_size), self.bg1[heart_name].edge_attr.repeat(batch_size, 1)
        x = self.conv2(x, edge_index, edge_attr)
        x = x.view(batch_size, -1, self.nf[2])
        x = torch.matmul(self.P2[heart_name], x)
        
        # # layer 3
        # x, edge_index, edge_attr = \
        #     x.view(batch_size, -1, self.nf[2], 1), self.bg2[heart_name].edge_index.repeat(1, batch_size), self.bg2[heart_name].edge_attr.repeat(batch_size, 1)
        # x = self.conv3(x, edge_index, edge_attr)
        # x = x.view(batch_size, -1, self.nf[3])
        # x = torch.matmul(self.P3[heart_name], x)

        #  # layer 4
        # x, edge_index, edge_attr = \
        #     x.view(batch_size, -1, self.nf[3], 1), self.bg3[heart_name].edge_index, self.bg3[heart_name].edge_attr
        # x = self.conv4(x, edge_index, edge_attr)
        # x = x.view(batch_size, -1, self.nf[4])
        # x = torch.matmul(self.P4[heart_name], x)

        #  # layer 5
        # x, edge_index, edge_attr = \
        #     x.view(batch_size, -1, self.nf[4], 1), self.bg4[heart_name].edge_index, self.bg4[heart_name].edge_attr
        # x = self.conv5(x, edge_index, edge_attr)
        # x = x.view(batch_size, -1, self.nf[5])
        # x = torch.matmul(self.P5[heart_name], x)

        #  # layer 6
        # x, edge_index, edge_attr = \
        #     x.view(batch_size, -1, self.nf[5], 1), self.bg5[heart_name].edge_index, self.bg5[heart_name].edge_attr
        # x = self.conv6(x, edge_index, edge_attr)
        # x = x.view(batch_size, -1, self.nf[6])
        # x = torch.matmul(self.P6[heart_name], x)

        # latent
        x = x.view(batch_size, -1, self.nf[2], 1)

        x = x.permute(0, 2, 1, 3).contiguous()
        x = F.elu(self.fce1(x), inplace=True)
        #x = F.elu(self.fce2(x))
        x = torch.tanh(self.fce2(x))

        x = x.permute(0, 2, 1, 3).contiguous()
        return x

class Decoder(nn.Module):
    def __init__(self, num_filters, latent_f_dim):
        super().__init__()
        self.nf = num_filters
        self.latent_f_dim = latent_f_dim

        self.fcd3 = nn.Conv2d(latent_f_dim, self.nf[3], 1)
        self.fcd4 = nn.Conv2d(self.nf[3], self.nf[2], 1)

        # self.deconv6 = Spatial_Block(self.nf[6], self.nf[5], dim=3, kernel_size=(3, 1),  norm=False)
        # self.deconv5 = Spatial_Block(self.nf[5], self.nf[4], dim=3, kernel_size=(3, 1),  norm=False)
        # self.deconv4 = Spatial_Block(self.nf[4], self.nf[3], dim=3, kernel_size=(3, 1),  norm=False)
        #self.deconv3 = Spatial_Block(self.nf[3], self.nf[2], dim=3, kernel_size=(3, 1),  norm=False)
        self.deconv2 = Spatial_Block(self.nf[2], self.nf[1], dim=3, kernel_size=(3, 1),  norm=False)
        self.deconv1 = Spatial_Block(self.nf[1], self.nf[0], dim=3, kernel_size=(3, 1),  norm=False)

        self.bg = dict()
        self.bg1 = dict()
        self.bg2 = dict()
        #self.bg3 = dict()
        # self.bg4 = dict()
        # self.bg5 = dict()

        self.P1 = dict()
        self.P2 = dict()
        #self.P3 = dict()
        # self.P4 = dict()
        # self.P5 = dict()
        # self.P6 = dict()
    
    def setup(self, heart_name, params):
        self.bg[heart_name] = params["bg"]
        self.bg1[heart_name] = params["bg1"]
        self.bg2[heart_name] = params["bg2"]
        #self.bg3[heart_name] = params["bg3"]
        # self.bg4[heart_name] = params["bg4"]
        # self.bg5[heart_name] = params["bg5"]
        
        self.P1[heart_name] = params["P1"]
        self.P2[heart_name] = params["P2"]
        #self.P3[heart_name] = params["P3"]
        # self.P4[heart_name] = params["P4"]
        # self.P5[heart_name] = params["P5"]
        # self.P6[heart_name] = params["P6"]

    
    def forward(self, x, heart_name): # torch.Size([3, 171, 32, 1])
        batch_size = x.shape[0]
        x = x.permute(0, 2, 1, 3).contiguous()

        x = F.elu(self.fcd3(x), inplace=True)
        x = F.elu(self.fcd4(x), inplace=True)
        x = x.permute(0, 2, 1, 3).contiguous()

        # x = x.view(batch_size, -1, self.nf[6])
        # x = torch.matmul(self.P6[heart_name], x)
        # x, edge_index, edge_attr = \
        #     x.view(batch_size, -1, self.nf[6], 1), self.bg5[heart_name].edge_index, self.bg5[heart_name].edge_attr
        # x = self.deconv6(x, edge_index, edge_attr)

        # x = x.view(batch_size, -1, self.nf[5])
        # x = torch.matmul(self.P5[heart_name], x)
        # x, edge_index, edge_attr = \
        #     x.view(batch_size, -1, self.nf[5], 1), self.bg4[heart_name].edge_index, self.bg4[heart_name].edge_attr
        # x = self.deconv5(x, edge_index, edge_attr)

        # x = x.view(batch_size, -1, self.nf[4])
        # x = torch.matmul(self.P4[heart_name], x)
        # x, edge_index, edge_attr = \
        #     x.view(batch_size, -1, self.nf[4], 1), self.bg3[heart_name].edge_index, self.bg3[heart_name].edge_attr
        # x = self.deconv4(x, edge_index, edge_attr)

        # x = x.view(batch_size, -1, self.nf[3])
        # x = torch.matmul(self.P3[heart_name], x)
        # x, edge_index, edge_attr = \
        #     x.view(batch_size, -1, self.nf[3], 1), self.bg2[heart_name].edge_index.repeat(1, batch_size), self.bg2[heart_name].edge_attr.repeat(batch_size, 1)
        # x = self.deconv3(x, edge_index, edge_attr)

        x = x.view(batch_size, -1, self.nf[2])
        x = torch.matmul(self.P2[heart_name], x)
        x, edge_index, edge_attr = \
            x.view(batch_size, -1, self.nf[2], 1), self.bg1[heart_name].edge_index.repeat(1, batch_size), self.bg1[heart_name].edge_attr.repeat(batch_size, 1)
        x = self.deconv2(x, edge_index, edge_attr)

        x = x.view(batch_size, -1, self.nf[1])
        x = torch.matmul(self.P1[heart_name], x)
        x, edge_index, edge_attr = \
            x.view(batch_size, -1, self.nf[1], 1), self.bg[heart_name].edge_index.repeat(1, batch_size), self.bg[heart_name].edge_attr.repeat(batch_size, 1)
        x = self.deconv1(x, edge_index, edge_attr)

        x = x.view(batch_size, -1, 1, 1)
        
        return x

# GCN (encoder - decoder) with Koopman

class BaseModel(nn.Module):
    """
    Base class for all models
    """
    @abstractmethod
    def forward(self, *inputs):
        """
        Forward pass logic

        :return: Model output
        """
        raise NotImplementedError

    def __str__(self):
        """
        Model prints with number of trainable parameters
        """
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        params = sum([np.prod(p.size()) for p in model_parameters])
        return super().__str__() + '\nTrainable parameters: {}'.format(params)

class GCNHeartOnly(BaseModel):
    def __init__(self,
                 num_filters,
                 latent_f_dim,
                 latent_node = 312):
        super().__init__()
        self.num_filters = num_filters
        self.latent_f_dim = latent_f_dim
        self.latent_node = latent_node

        self.encoder = Encoder(num_filters, latent_f_dim)
        self.decoder = Decoder(num_filters, latent_f_dim)

        # Learned Koopman operator parameters
        self.obsdim = latent_node*latent_f_dim
        self.kMatrixDiag = nn.Parameter(torch.linspace(1, 0, self.obsdim))

        # Off-diagonal indices
        xidx = []
        yidx = []
        for i in range(1, 5):
            yidx.append(np.arange(i, self.obsdim))
            xidx.append(np.arange(0, self.obsdim-i))
        self.xidx = torch.LongTensor(np.concatenate(xidx))
        self.yidx = torch.LongTensor(np.concatenate(yidx))


        self.kMatrixUT = nn.Parameter(0.1*torch.rand(self.xidx.size(0)))
        self.kMatrixLT = nn.Parameter(0.1*torch.rand(self.xidx.size(0)))
    
    def setup(self, heart_name, params1, params2):
        self.encoder.setup(heart_name, params1)
        self.decoder.setup(heart_name, params2)
    
    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu
    
    def latent_modeling(self, z, heart_name):
        # TODO: need to design a graph-specific probabilistic model in latent space
        raise NotImplemented
    
    def forward(self, x, heart_name):
        z = self.encoder(x, heart_name)
        x = self.decoder(z, heart_name)
        # return (x, None), (mu, logvar)
        return z, x

    def koopmanOperation(self, g: Tensor) -> Tensor:
        """Applies the learned Koopman operator on the given observables

        Args:
            g (Tensor): [B, n_embd] Koopman observables

        Returns:
            Tensor: [B, n_embd] Koopman observables at the next time-step
        """
        # Koopman operator
        kMatrix = Variable(torch.zeros(g.size(0), self.obsdim, self.obsdim)).to(device)
        # Populate the off diagonal terms
        kMatrix[:,self.xidx, self.yidx] = self.kMatrixUT
        kMatrix[:,self.yidx, self.xidx] = self.kMatrixLT

        # Populate the diagonal
        ind = np.diag_indices(kMatrix.shape[1])
        #self.kMatrixDiag = self.kMatrixDiagNet(100*visc)
        kMatrix[:, ind[0], ind[1]] = self.kMatrixDiag

        # Apply Koopman operation
        gnext = torch.bmm(kMatrix, g.unsqueeze(-1))
        self.kMatrix = kMatrix
        return gnext.squeeze(-1) # Squeeze empty dim from bmm

    def recover(self, g: torch.Tensor, heart_name) -> torch.Tensor:
        """Recovers feature tensor from Koopman observables

        Args:
            g (Tensor): [B, n_embd] Koopman observables

        Returns:
            (Tensor): [B, 1, H, W] Physical feature tensor
        """
        x = self.decoder(g,heart_name)

        return x

    @property
    def koopmanOperator(self, requires_grad: bool =True) -> Tensor:
        """Current Koopman operator

        Args:
            requires_grad (bool, optional): If to return with gradient storage. Defaults to True

        Returns:
            Tensor: Full Koopman operator tensor
        """
        if not requires_grad:
            return self.kMatrix.detach()
        else:
            return self.kMatrix



# functions needed for GCN

def repeat(src, length):
    if isinstance(src, numbers.Number):
        src = list(itertools.repeat(src, length))
    return src

def node_degree(index, num_nodes=None, dtype=None, device=None):
    num_nodes = index.max().item() + 1 if num_nodes is None else num_nodes
    out = torch.zeros((num_nodes), dtype=dtype, device=device)
    return out.scatter_add_(0, index, out.new_ones((index.size(0))))

def expand(batch_size, num_nodes, T, edge_index, edge_attr, sample_rate=None):
    num_edges = int(edge_index.shape[1] / batch_size)
    edge_index = edge_index[:, 0:num_edges]
    edge_attr = edge_attr[0:num_edges, :]


    sample_number = int(sample_rate * num_edges) if sample_rate is not None else num_edges
    selected_edges = torch.zeros(edge_index.shape[0], batch_size * T * sample_number).to(device)
    selected_attrs = torch.zeros(batch_size * T * sample_number, edge_attr.shape[1]).to(device)

    for i in range(batch_size * T):
        chunk = edge_index + num_nodes * i
        if sample_rate is not None:
            index = np.random.choice(num_edges, sample_number, replace=False)
            index = np.sort(index)
        else:
            index = np.arange(num_edges)
        selected_edges[:, sample_number * i:sample_number * (i + 1)] = chunk[:, index]
        selected_attrs[sample_number * i:sample_number * (i + 1), :] = edge_attr[index, :]

    selected_edges = selected_edges.long()
    return selected_edges, selected_attrs

def load_graph(filename, load_torso=0, graph_method=None):
    with open(filename + '.pickle', 'rb') as f:
        g = pickle.load(f)
        g1 = pickle.load(f)
        g2 = pickle.load(f)
        g3 = pickle.load(f)
        g4 = pickle.load(f)
        g5 = pickle.load(f)
        g6 = pickle.load(f)
        g5_unpool = pickle.load(f) 
        g4_unpool = pickle.load(f)
        g3_unpool = pickle.load(f)
        g2_unpool = pickle.load(f)
        g1_unpool = pickle.load(f)

        P1 = pickle.load(f)
        P2 = pickle.load(f)
        P3 = pickle.load(f)
        P4 = pickle.load(f)
        P5 = pickle.load(f)
        P6 = pickle.load(f)

        return g, g1, g2, g3, g4, g5, g6, g5_unpool, g4_unpool, g3_unpool, g2_unpool, g1_unpool, P1, P2, P3, P4, P5, P6
