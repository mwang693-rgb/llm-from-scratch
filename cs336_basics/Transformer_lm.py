import torch
from torch import nn, Tensor
from .Embedding import embedding
from .Transformerblock import Transformerblock
from .Linear import Linear
from .RMSNorm import RMSNorm
class Transformer_lm(nn.Module):
    def __init__(self,d_model : int,
                 num_head: int,
                 d_ff: int,
                 vocab_size:int, 
                 context_length:int,
                 num_layer:int,
                 rope_theta:int,
                 tie_embeddings: bool = False):
            super().__init__()
            self.Embedding = embedding(vocab_size,d_model)
            self.layer = nn.ModuleList([Transformerblock(d_model,num_head,d_ff,context_length,rope_theta) for _ in range(num_layer)])
            self.Norm = RMSNorm(d_model)
            self.lm_head = Linear(d_model, vocab_size)
            self.context_length = context_length
            # 默认 False = 作业要求的非共享版本。
            # True = 共享版本：输入 embedding 直接用 lm_head 的那块矩阵（两者形状都是 vocab×d_model），
            # 沿用 lm_head 的小初始化。embedding 仍照常先初始化一次再被替换，
            # 这样随机数消耗和非共享版完全一样，其余各层的初始权重两版逐位相同。
            self.tie_embeddings = tie_embeddings
            if tie_embeddings:
                self.Embedding.weight = self.lm_head.weights
    def forward(self, sentence : Tensor) -> Tensor:
        x = self.Embedding(sentence)
        for block in self.layer:
            x = block(x)
        x = self.Norm(x)
        return self.lm_head(x)
    
    


        

        
        

    

                                         
                                       