"""Image and speech encoders used by SRARef (inference only).

DINOv2ViT     : DINOv2 ViT-B/14 (frozen), 392 px input -> 28x28 patch tokens
SpeechEncoder : HuBERT-base -> layer-weighted frame features -> K ordered segment tokens
                (token k aggregates only the frames of the k-th of K equal segments of the spoken part)
All weights, including those of DINOv2 and HuBERT, are loaded from the SRARef checkpoint.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import HubertConfig, HubertModel


# ------------------------------------------------------------------------------------------------------ DINOv2
class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ls2 = LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class DINOv2ViT(nn.Module):
    def __init__(self, img_size=392, patch_size=14, embed_dim=768, depth=12, num_heads=12):
        super().__init__()
        self.grid = img_size // patch_size
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.grid * self.grid, embed_dim))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, img):
        B = img.shape[0]
        x = self.patch_embed(img).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], 1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 1:]


# ------------------------------------------------------------------------------------------------------ speech
class SpeechEncoder(nn.Module):
    def __init__(self, hubert_config="facebook/hubert-base-ls960", out_dim=768, num_queries=32, num_layers=2,
                 num_heads=8, temporal_overlap=0.25, dropout=0.1):
        super().__init__()
        self.num_heads, self.num_queries, self.temporal_overlap = num_heads, num_queries, float(temporal_overlap)
        self.hubert = HubertModel(HubertConfig.from_pretrained(hubert_config))
        hid, n_hidden = self.hubert.config.hidden_size, self.hubert.config.num_hidden_layers
        self.layer_weights = nn.Parameter(torch.zeros(n_hidden + 1))
        self.proj_in = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, out_dim))
        self.queries = nn.Parameter(torch.zeros(num_queries, out_dim))
        layer = nn.TransformerDecoderLayer(d_model=out_dim, nhead=num_heads, dim_feedforward=out_dim * 4,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.aggregator = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(out_dim)

    @torch.no_grad()
    def speech_end(self, audio, audio_len, sr=16000, win=0.02, rel_db=-35.0, pad=0.05):
        """Sample index where speech ends (energy VAD): last 20 ms window above peak - 35 dB, plus 50 ms."""
        B, T = audio.shape
        hop = int(sr * win)
        n = T // hop
        rms = audio[:, : n * hop].reshape(B, n, hop).float().pow(2).mean(-1).sqrt()
        idx = torch.arange(n, device=audio.device)[None, :]
        valid = idx < (audio_len[:, None].float() / hop)
        rms = rms.masked_fill(~valid, 0.0)
        thr = rms.max(1, keepdim=True).values * (10 ** (rel_db / 20))
        last = torch.where((rms > thr) & valid, idx, torch.full_like(idx, -1)).max(1).values
        end = ((last + 1) * hop + int(sr * pad)).clamp(max=T)
        return torch.where(last < 0, audio_len, torch.minimum(end, audio_len))

    def segment_mask(self, audio, audio_len, num_frames):
        """(B*heads, K, T') bool, True = token k may not attend frame t."""
        end = self.speech_end(audio, audio_len)
        L = self.hubert._get_feat_extract_output_lengths(end).clamp(min=1).float()
        K = self.num_queries
        t = torch.arange(num_frames, device=audio.device).float()[None, None, :]
        k = torch.arange(K, device=audio.device).float()[None, :, None]
        Lb = L[:, None, None]
        seg = Lb / K
        lo = torch.minimum(torch.floor((k - self.temporal_overlap) * seg).clamp(min=0.0), Lb - 1.0)
        hi = torch.minimum(torch.maximum(torch.ceil((k + 1 + self.temporal_overlap) * seg), lo + 1.0), Lb)
        inside = (t >= lo) & (t < hi)
        return (~inside).repeat_interleave(self.num_heads, dim=0)

    def forward(self, audio, audio_len):
        """audio (B, T) 16 kHz zero-padded, audio_len (B,) -> tokens (B, K, out_dim)"""
        audio_len = audio_len.reshape(-1).to(audio.device)
        out = self.hubert(audio, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=0)
        feat = (hs * F.softmax(self.layer_weights, dim=0)[:, None, None, None]).sum(0)
        feat = self.proj_in(feat)
        B, K = feat.shape[0], self.num_queries
        blocked = self.segment_mask(audio, audio_len, feat.shape[1])
        mem_mask = torch.zeros(blocked.shape, dtype=feat.dtype, device=feat.device).masked_fill(blocked, -1e4)
        tgt_mask = torch.full((K, K), -1e4, dtype=feat.dtype, device=feat.device).fill_diagonal_(0.0)
        q = self.queries[None].expand(B, -1, -1)
        tokens = self.aggregator(tgt=q, memory=feat, memory_mask=mem_mask, tgt_mask=tgt_mask)
        return self.out_norm(tokens)
