"""Class-associated Proto-BagNet with sparse, prediction-linked spatial evidence."""
import torch
from torch import nn
from torch.nn import functional as F
from .bagnet_softcam_global_context import BagNetSoftCAMGlobalContext


class ProtoBagNetSoftCAM(nn.Module):
    active_names=("local",)
    def __init__(self,classes=5,channels=16,per_class=2,topk=5):
        super().__init__()
        if min(classes,channels,per_class,topk)<1: raise ValueError("Positive dimensions required")
        self.local=BagNetSoftCAMGlobalContext(classes=classes,mode="local").local
        self.projection=nn.Conv2d(2048,channels,1)
        self.prototypes=nn.Parameter(torch.rand(classes*per_class,channels))
        self.prototype_weights=nn.Parameter(torch.zeros(classes,per_class))
        self.bias=nn.Parameter(torch.zeros(classes))
        self.register_buffer("prototype_classes",torch.arange(classes).repeat_interleave(per_class))
        self.classes,self.per_class,self.topk=classes,per_class,topk

    def features(self,x):
        return self.projection(self.local(x)).sigmoid()

    def from_features(self,z):
        with torch.autocast(device_type=z.device.type,enabled=False):
            z=z.float()
            p=self.prototypes
            distances=(z.square().sum(1,keepdim=True)-2*F.conv2d(z,p[:,:,None,None])
                       +p.square().sum(1)[None,:,None,None]).clamp_min(0)/p.shape[1]
            similarities=torch.log((distances+1)/(distances+1e-4))
            flat=similarities.flatten(2)
            k=min(self.topk,flat.shape[-1])
            values,indices=flat.topk(k,dim=-1)
            sparse=torch.zeros_like(flat).scatter(-1,indices,values/k)
            weighted=sparse.reshape(z.shape[0],self.classes,self.per_class,-1)
            weighted=weighted*self.prototype_weights.softmax(1)[None,:,:,None]
            # Multiply by spatial area so mean pooling exactly equals prototype aggregation.
            evidence=weighted.sum(2).reshape(z.shape[0],self.classes,*z.shape[-2:])*flat.shape[-1]
            scores=evidence.mean((-2,-1))
        return {"maps":{"local":evidence},"logits":scores+self.bias,
                "weights":scores.new_ones(1,self.classes),"contributions":scores[:,None],
                "distances":distances,"similarities":similarities,"features":z}

    def forward(self,x):
        return self.from_features(self.features(x))

    @staticmethod
    def sparsity(output):
        return output["logits"].new_zeros(())

    def prototype_loss(self,output,target):
        nearest=output["distances"].flatten(2).min(-1).values
        own=target[:,None]==self.prototype_classes[None]
        cluster=nearest.masked_fill(~own,float("inf")).min(1).values.mean()
        other=nearest.masked_fill(own,float("inf")).min(1).values
        separation=F.relu(.2-other).mean()
        p=self.prototypes.reshape(self.classes,self.per_class,-1)
        if self.per_class>1:
            pair=(p[:,:,None]-p[:,None,:]).square().mean(-1)
            mask=torch.triu(torch.ones(self.per_class,self.per_class,device=p.device,dtype=torch.bool),1)
            diversity=F.relu(.05-pair[:,mask]).mean()
        else:
            diversity=p.sum()*0
        return .1*cluster+.1*separation+.01*diversity
