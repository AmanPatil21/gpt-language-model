# this file contains the implementation of a GPT language model with a static KV cache
import torch
import time
import statistics
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)

batch_size = 64
block_size = 256
max_iters = 3000
eval_interval = 500
learning_rate = 3e-4
n_embd = 384
n_heads = 4
n_layer = 4
dropout = 0.2
device = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters = 200
print(f"device :{device}")
with open("/kaggle/input/datasets/amanpatilnyu/inputtxt/input.txt", "r", encoding="utf-8") as f:
    text = f.read()


chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"Vocab size : {vocab_size}")
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[c] for c in l])


data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, use_cache):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.use_cache = use_cache
        self.cache_position = 0
        self.cache_capacity = block_size
        self.k_cache = None
        self.v_cache = None
        self.qkv = nn.Linear(n_embd , 3 * n_embd , bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size , block_size)))
        self.proj = nn.Linear(n_embd, n_embd)
        self.atten_dropout = nn.Dropout(dropout)
        self.dropout = nn.Dropout(dropout)

    def reset_cache(self):
        self.k_cache= None
        self.v_cache= None
        self.cache_position= 0

    def init_cache(self, k, v):
        B,H , T, D = k.shape
        self.k_cache = torch.empty((B,H, self.cache_capacity, D), device=k.device, dtype=k.dtype)
        self.v_cache = torch.empty((B,H, self.cache_capacity, D), device=v.device, dtype=v.dtype)
        self.cache_position = 0

    def forward(self, x):
        # out = torch.cat([h(x) for h in self.head], dim=-1)
        B , T , C = x.shape
        # k = self.key(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        # q = self.query(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        # v = self.value(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2)

        qkv = self.qkv(x)
        q,k,v = qkv.chunk(3, dim=-1)
        q = q.view(B,T,self.num_heads, self.head_size).transpose(1,2)
        k = k.view(B,T, self.num_heads, self.head_size).transpose(1,2)
        v = v.view(B,T, self.num_heads, self.head_size).transpose(1,2)
        
        if self.use_cache:
            if self.k_cache is None:
                self.init_cache(k,v)
            start = self.cache_position
            end= start + T

            if end > self.cache_capacity:
                raise ValueError("Cache capacity exceeded")
            self.k_cache[:,:,start:end,:] = k.detach()
            self.v_cache[:,:, start:end,:] = v.detach()
            self.cache_position = end
            k = self.k_cache[:,:,:self.cache_position,:]
            v = self.v_cache[:,:,:self.cache_position,:]
        wei = q @ k.transpose(-2,-1) * k.shape[-1]** -0.5

        if self.use_cache :
            if T>1 :
                past_len = self.cache_position - T
                q_pos = torch.arange(past_len, past_len+T, device=x.device)
                k_pos = torch.arange(k.shape[-2], device=x.device)
                mask = k_pos[None,:] <= q_pos[:,None]  
                wei = wei.masked_fill(~mask, float("-inf"))
        else:
            wei = wei.masked_fill(self.tril[:T,:T]==0 , float("-inf"))

        wei = F.softmax(wei, dim=-1)
        wei = self.atten_dropout(wei)
        # Batched attention output
        # (B, H, T, S) @ (B, H, S, D)
        # -> (B, H, T, D)
        out = wei @ v
        # Combine attention heads
        # (B, H, T, D) -> (B, T, H, D)
        # -> (B, T, C)

        out = out.transpose(1,2).contiguous().view(B,T,C)
        out = self.proj(out)
        out = self.dropout(out)
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, num_heads, n_embd, use_cache):
        super().__init__()
        head_size = n_embd // num_heads
        self.sa = MultiHeadAttention(num_heads, head_size, use_cache)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class FusedQKVGpt(nn.Module):
    def __init__(self, use_cache=False):
        super().__init__()
        self.use_cache = use_cache
        self.toeken_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_heads, n_embd, use_cache) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        token_emb = self.toeken_embedding_table(
            idx
        )  # b - batch , t - time  , c - channel
        past_len = 0
        first_attention = self.blocks[0].sa
        if first_attention.use_cache and first_attention.k_cache is not None:
            past_len = first_attention.cache_position

        if past_len + T > block_size:
            raise ValueError("KV cache exceeds block_size")
        position = torch.arange(past_len, past_len + T, device=idx.device)
        pos_emb = self.position_embedding_table(position)  # (T,C)
        x = token_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def set_cache(self, use_cache):
        self.use_cache = use_cache

        for block in self.blocks:
            block.sa.reset_cache()
            block.sa.use_cache = use_cache

    @torch.no_grad()
    def prefill(self, idx):
        self.eval()
        self.set_cache(True)
        idx_cond = idx[:, -block_size:]
        logits, _ = self(idx_cond)
        return logits

    @torch.no_grad()
    def decode(self, idx):
        logits, _ = self(idx)
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, use_cache=False):

        # print(f"Generate called: use_cache={use_cache}")
        self.eval()
        self.set_cache(use_cache)
        # print("Cache initialized")

        try:
            if max_new_tokens <= 0:
                return idx
            if not use_cache:
                for _ in range(max_new_tokens):
                    idx_cond = idx[:, -block_size:]
                    # idx = (B, T)
                    logits, loss = self(idx_cond)
                    logits = logits[:, -1, :]
                    probs = F.softmax(logits, dim=1)  # (B, C)
                    idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
                    idx = torch.concat((idx, idx_next), dim=1)
                return idx

            # K-V cache enabled :
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            # print("Prefill completed")
            # print("Logits shape:", logits.shape)

            for step in range(max_new_tokens):

                logits_last = logits[:, -1, :]
                probs = F.softmax(logits_last, dim=1)
                idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.concat((idx, idx_next), dim=1)
                if step == max_new_tokens - 1:
                    break
                first_attention = self.blocks[0].sa
                # print("K cache shape:", first_head.k_cache.shape)
                cache_len = first_attention.cache_position
                # print(f"Step: {step}, Cache length: {cache_len}")
                if cache_len >= block_size:
                    self.set_cache(True)
                    idx_cond = idx[:, -block_size:]
                    logits, _ = self(idx_cond)
                else:
                    logits, _ = self(idx_next)
            return idx
        finally:
            self.set_cache(False)


def transfer_weights(source_model, target_model):
    source_list = source_model.state_dict()
    target_list = target_model.state_dict()

    transfer_state ={}

    for name in target_list :
        if name in source_list:
            if target_list[name].shape == source_list[name].shape:
                transfer_state[name] = source_list[name]

    for i , block in enumerate(source_model.blocks) :
        attention = block.sa
        q_weight = attention.query.weight.detach()
        k_weight = attention.key.weight.detach()
        v_weight = attention.value.weight.detach()
        transfer_state[f"blocks.{i}.sa.qkv.weight"] = torch.cat([q_weight , k_weight,v_weight],dim=0)
    target_model.load_state_dict(transfer_state , strict=True)
    return target_model
