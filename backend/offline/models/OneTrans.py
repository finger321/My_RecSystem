import torch.nn as nn
from einops import rearrange, einsum
from ..basic.layers import EmbeddingLayer
from ..basic.layers import RMSNorm
import torch
import torch.nn.functional as F
import math
class OneTransTokenizer(nn.Module):
    def __init__(self, seq_features, ns_features, num_ns_tokens, hidden_dim ):
        super(OneTransTokenizer, self).__init__()
        self.seq_features = seq_features
        self.ns_features = ns_features
        self.num_ns_tokens = num_ns_tokens
        self.hidden_dim = hidden_dim
        self.embedding = EmbeddingLayer(seq_features + ns_features)

        ns_input_dim = sum(f.embed_dim for f in ns_features)
        
        #一个MLP用于
        self.auto_split = nn.Sequential(
            nn.Linear(ns_input_dim, hidden_dim * num_ns_tokens),
            nn.ReLU(),
            nn.Linear(hidden_dim * num_ns_tokens, hidden_dim * num_ns_tokens),
        )
        
        seq_embed_dim = seq_features[0].embed_dim
        if seq_embed_dim != hidden_dim:
            self.seq_proj = nn.Linear(seq_embed_dim, hidden_dim)
        else:
            self.seq_proj = nn.Identity()
    def forward(self, x):

        #[B,1,L,D] -> [B,L,D]
        s_tokens = self.embedding(x, self.seq_features, squeeze_dim = False)
        s_tokens = s_tokens.sum(dim=1)
        s_tokens = self.seq_proj(s_tokens)

        #[B, num_ns_features * D]
        ns_emb = self.embedding(x, self.ns_features, squeeze_dim=True)
        ns_tokens = self.auto_split(ns_emb)
        ns_tokens = rearrange(ns_tokens,"B (hidden_dim  num_ns_tokens) -> B  num_ns_tokens hidden_dim",num_ns_tokens = self.num_ns_tokens) 
        
        s_mask = (x[self.seq_features[0].name] != 0 ).to(s_tokens.device)


        return s_tokens, ns_tokens, s_mask

class MixedAttention(nn.Module):
    def __init__(self, d_model, num_heads,num_ns_tokens, dropout_rate):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_ns_tokens = num_ns_tokens
        
        self.q_proj_s = nn.Linear(d_model, d_model)
        self.k_proj_s = nn.Linear(d_model, d_model)
        self.v_proj_s = nn.Linear(d_model, d_model)
        
        self.q_proj_ns = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_ns_tokens)])
        self.k_proj_ns = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_ns_tokens)])
        self.v_proj_ns = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_ns_tokens)])

        self.out_proj = nn.Linear(d_model, d_model)
    
    def forward(self, x, token_mask = None):
        #x [b, len_s + len_ns, d_model]
        bs, seq_len, _ = x.shape

        s_tokens = x[:, :-self.num_ns_tokens, :]
        ns_tokens = x[:, -self.num_ns_tokens:, :]

        q_s = self.q_proj_s(s_tokens)
        k_s = self.k_proj_s(s_tokens)
        v_s = self.v_proj_s(s_tokens)

        q_ns = [self.q_proj_ns[i](ns_tokens[:, i:i+1, :]) for i in range(self.num_ns_tokens)]
        k_ns = [self.k_proj_ns[i](ns_tokens[:, i:i+1, :]) for i in range(self.num_ns_tokens)]
        v_ns = [self.v_proj_ns[i](ns_tokens[:, i:i+1, :]) for i in range(self.num_ns_tokens)]

        q = torch.cat([q_s, *q_ns], dim=1)
        k = torch.cat([k_s, *k_ns], dim=1)
        v = torch.cat([v_s, *v_ns], dim=1)
        

        q = rearrange(q, "b n (h d) -> b h n d",h = self.num_heads)
        k = rearrange(k, "b n (h d) -> b h n d",h = self.num_heads)
        v = rearrange(v, "b n (h d) -> b h n d",h = self.num_heads)

        # causal mask
        logits = einsum(q, k, "b h q d, b h k d -> b h q k") / (self.head_dim ** 0.5)


        causal_mask = torch.triu(
            torch.ones(logits.size(-2), logits.size(-1), device=logits.device, dtype=torch.bool),
            diagonal=1,
        )
        logits = logits.masked_fill(causal_mask, float("-inf"))

        if token_mask is not None:
            key_padding_mask = token_mask[:, None, None, :]   # [B,1,1,T]
            logits = logits.masked_fill(~key_padding_mask, float("-inf"))

        all_inf_rows = torch.isinf(logits).all(dim=-1, keepdim=True)
        logits = torch.where(all_inf_rows, torch.zeros_like(logits), logits)

        attn = F.softmax(logits, dim=-1)

        out = einsum(attn, v, "b h q k, b h k d -> b h q d")
        out = rearrange(out, "b h q d -> b q (h d)")

        if token_mask is not None:
            out = out * token_mask.unsqueeze(-1).to(out.dtype)

        out = self.out_proj(out)
        return out

    
class MixedFFN(nn.Module):
    def __init__(self, d_model, d_ff, num_ns_tokens, activation: str = 'gelu', dropout_rate: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_ns_tokens = num_ns_tokens

        if activation == 'gelu':
            self.act = nn.GELU()
        elif activation == 'relu':
            self.act = nn.ReLU()
        else:
            raise ValueError(f"Activation {activation} not supported")

        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()

        self.fc1_s = nn.Linear(d_model, d_ff)
        self.fc2_s = nn.Linear(d_ff, d_model)

        self.fc1_ns_list  = nn.ModuleList([nn.Linear(d_model, d_ff) for _ in range(self.num_ns_tokens)])
        self.fc2_ns_list  = nn.ModuleList([nn.Linear(d_ff, d_model) for _ in range(self.num_ns_tokens)])
    
    def forward(self, x):

        s_tokens = x[:, : -self.num_ns_tokens, :]
        ns_tokens = x[:, -self.num_ns_tokens:, :]

        out_s = self.fc2_s(self.act(self.fc1_s(s_tokens)))

        out_ns_list = [self.fc2_ns_list[i](self.act(self.fc1_ns_list[i](ns_tokens[:, i:i+1, :])))
                       for i in range(self.num_ns_tokens)]
        out_ns = torch.cat(out_ns_list, dim=1)
        out = torch.cat([out_s, out_ns], dim=1) # (B, L_s+L_ns, D)
        return out
    
class OneTransBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_ns_tokens, dropout_rate=0):
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps=1e-6)
        self.norm2 = RMSNorm(d_model, eps=1e-6)
        self.attn = MixedAttention(d_model = d_model, num_heads = num_heads, num_ns_tokens = num_ns_tokens, dropout_rate = dropout_rate)
        self.ffn = MixedFFN(d_model, d_ff, num_ns_tokens = num_ns_tokens, dropout_rate = dropout_rate)
    
    def forward(self, x, token_mask):
        x = x + self.attn(self.norm1(x), token_mask)
        has_nan = torch.isnan(x).any()
        #print("attention后是否存在 NaN:", has_nan) 
        x = x + self.ffn(self.norm2(x))
        has_nan = torch.isnan(x).any()
        #print("FFN后是否存在 NaN:", has_nan) 
        return x
    
def compute_pyramid_schedule(L_s_init, L_s_final, num_layers, round_to=32):
    """返回每层保留的序列 token 数量列表，长度为 num_layers"""
    schedule = []
    for i in range(num_layers):
        # 线性插值：i=0 -> L_s_init, i=num_layers-1 -> L_s_final
        ratio = i / (num_layers - 1)
        L_cur = L_s_init + ratio * (L_s_final - L_s_init)
        if round_to:
            L_cur = int(round(L_cur / round_to) * round_to)
        schedule.append(max(L_s_final, L_cur))  # 确保不低于最终值
    return schedule
class OneTrans(nn.Module):
    def __init__(self,seq_features,ns_features, d_model, num_heads, num_layers, d_ff, num_ns_tokens, dropout_rate, L_s_init, L_s_final):
        super().__init__()
        self.tokenizer = OneTransTokenizer(seq_features = seq_features, ns_features = ns_features, num_ns_tokens = num_ns_tokens, hidden_dim = d_model)
        self.num_layers = num_layers
        self.layers = nn.ModuleList(
        [
            OneTransBlock(
                d_model = d_model, 
                num_heads = num_heads, 
                d_ff = d_ff, 
                num_ns_tokens = num_ns_tokens, 
                dropout_rate = dropout_rate) 
                for _ in range(num_layers)     
        ])
        self.rmsnorm_final = RMSNorm(d_model)
        self.final_head = nn.Linear(d_model, 1)


        self.L_s_init = L_s_init
        self.L_s_final = L_s_final
        self.len_seq_scheduler = compute_pyramid_schedule(L_s_init, L_s_final, num_layers, round_to=2)
        #print(self.len_seq_scheduler)

    def forward(self, x):
        s_tokens, ns_tokens, s_mask = self.tokenizer(x)
        #print("s_mask.shape ",s_mask.shape)



        has_nan = torch.isnan(s_tokens).any()
        #print("s_tokens是否存在 NaN:", has_nan)
        has_nan = torch.isnan(ns_tokens).any()
        #print("ns_tokens是否存在 NaN:", has_nan)


        b, len_s, _ = s_tokens.shape
        len_ns = ns_tokens.shape[1]

        tokens = torch.cat([s_tokens, ns_tokens], dim=1)
        ns_mask = torch.ones(b, len_ns, dtype = torch.bool, device = tokens.device)
        token_mask = torch.cat([s_mask, ns_mask], dim=1)
        
        for i, layer in  enumerate(self.layers):
            #print("s_mask.shape ",s_mask.shape)
            #print("s_mask = ",s_mask)
            #print("进入第"+str(i)+"个layer")
            tokens = layer(tokens, token_mask = token_mask)

            has_nan = torch.isnan(tokens).any()
            #print("第"+str(i)+"个layer后是否存在 NaN:", has_nan) 

                        

            # 进行Pyramid
            s_tokens = tokens[:, :len_s]
            ns_tokens = tokens[:, len_s:]
            # 截取
            len_s = self.len_seq_scheduler[i]
            s_tokens = s_tokens[:,-len_s :, :]
            tokens = torch.cat([s_tokens, ns_tokens], dim = 1)
            # 重建token_mask
            s_mask = token_mask[:,:-len_ns]
            s_mask = s_mask[:,-len_s:]
            token_mask = torch.cat([s_mask, ns_mask], dim = 1)
        #exit()
        tokens = self.rmsnorm_final(tokens)
        ns_states = tokens[:, len_s:, :]
        pooled_ns = ns_states.mean(dim=1)
        logits = self.final_head(pooled_ns)
        return logits.squeeze(-1)
    
