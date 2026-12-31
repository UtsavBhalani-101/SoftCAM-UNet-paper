"""Spatial spline KAN evidence generation on a BagNet-33 backbone."""
import math
from contextlib import nullcontext
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .bagnet_softcam_global_context import BagNetSoftCAMGlobalContext


class SplineKANLinear(nn.Module):
    """Sum learnable cubic B-spline edge functions and a SiLU base term.

    Inputs are mapped into a fixed [-1,1] spline domain with tanh.
    Grid adaptation is deliberately absent, so DDP needs no knot synchronization.
    """
    def __init__(self, inputs, outputs, grid_size=5, degree=3):
        super().__init__()
        if grid_size < 1 or degree < 1:
            raise ValueError("Grid size and spline degree must be positive")
        self.degree = degree
        self.register_buffer("knots", torch.arange(-degree,grid_size+degree+1).float()*2/grid_size-1)
        self.base = nn.Parameter(torch.empty(outputs,inputs))
        self.coefficients = nn.Parameter(torch.empty(outputs,inputs,grid_size+degree))
        self.bias = nn.Parameter(torch.zeros(outputs))
        nn.init.kaiming_uniform_(self.base,a=math.sqrt(5))
        nn.init.normal_(self.coefficients,std=.02)

    def basis(self, bounded):
        x=bounded.unsqueeze(-1)
        t=self.knots
        basis=((x>=t[:-1]) & (x<t[1:])).to(x.dtype)
        for k in range(1,self.degree+1):
            left=(x-t[:-(k+1)])/(t[k:-1]-t[:-(k+1)])
            right=(t[k+1:]-x)/(t[k+1:]-t[1:-k])
            basis=left*basis[...,:-1]+right*basis[...,1:]
        return basis

    def forward(self, x):
        # Keep spline recursion and accumulation in fp32 under CUDA AMP.
        context = (nullcontext() if x.device.type=="meta" else
                   torch.autocast(device_type=x.device.type,enabled=False))
        with context:
            x=x.float().tanh()
            bases=self.basis(x).flatten(-2)
            return F.linear(F.silu(x),self.base,self.bias)+F.linear(
                bases,self.coefficients.flatten(1))


class BagNetSoftCAMKAN(nn.Module):
    active_names=("local",)

    def __init__(self, classes=5, head="kan", bottleneck=16, hidden=16,
                 grid_size=5, chunk_size=1024):
        super().__init__()
        if head not in ("kan","mlp") or min(bottleneck,hidden,grid_size,chunk_size)<1:
            raise ValueError("Invalid head or dimensions")
        foundation=BagNetSoftCAMGlobalContext(classes=classes,mode="local")
        self.local=foundation.local
        self.projection=nn.Conv2d(2048,bottleneck,1)
        self.head_type=head
        self.chunk_size=chunk_size
        # Both candidates share the projection. Match remaining head parameters.
        target=(bottleneck*hidden+hidden*classes)*(grid_size+4)+hidden+classes
        self.mlp_hidden=max(1,round((target-classes)/(bottleneck+classes+1)))
        if head=="kan":
            self.evidence_head=nn.Sequential(
                SplineKANLinear(bottleneck,hidden,grid_size),
                SplineKANLinear(hidden,classes,grid_size))
        else:
            self.evidence_head=nn.Sequential(nn.Linear(bottleneck,self.mlp_hidden),
                                            nn.SiLU(),nn.Linear(self.mlp_hidden,classes))
        self.classes=classes
        self.bias=nn.Parameter(torch.zeros(classes))

    def head_maps(self, features):
        batch,channels,height,width=features.shape
        positions=features.permute(0,2,3,1).reshape(-1,channels)
        pieces=[]
        for chunk in positions.split(self.chunk_size):
            if self.training and torch.is_grad_enabled():
                piece=checkpoint(self.evidence_head,chunk,use_reentrant=False)
            else:
                piece=self.evidence_head(chunk)
            pieces.append(piece)
        return torch.cat(pieces).reshape(batch,height,width,self.classes).permute(0,3,1,2)

    def forward(self,x):
        evidence=self.head_maps(self.projection(self.local(x)))
        scores=evidence.mean((-2,-1))
        return {"maps":{"local":evidence},"logits":scores+self.bias,
                "weights":scores.new_ones(1,self.classes),
                "contributions":scores[:,None]}

    sparsity=staticmethod(BagNetSoftCAMGlobalContext.sparsity)

    def load_sparse_local(self,state):
        state={k.removeprefix("module."):v for k,v in state.items()}
        self.local.load_state_dict({k.removeprefix("sequential."):v for k,v in state.items()
                                   if k.startswith("sequential.")},strict=True)
