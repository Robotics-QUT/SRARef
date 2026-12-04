"""SRARef inference model: speech + image -> referred box.

    image   DINOv2 ViT-B/14 patches -> linear projection (d=256) + 2-D sine position
    speech  HuBERT segment tokens   -> linear projection (d=256) + 1-D sine position + learned order code
    fusion  4 co-attention layers (vision and speech streams updated jointly)
    predict DETR-style decoder, 20 queries -> box, objectness, referring logit;
            score = sigmoid(referring) * sqrt(sigmoid(objectness)), the top-scoring box is the prediction
Only the inference path is released.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import DINOv2ViT, SpeechEncoder


def box_cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def sine_pos_2d(h, w, dim, device, temperature=10000.0):
    y = torch.arange(h, device=device, dtype=torch.float32)[:, None].expand(h, w)
    x = torch.arange(w, device=device, dtype=torch.float32)[None, :].expand(h, w)
    y = (y + 0.5) / h * 2 * math.pi
    x = (x + 0.5) / w * 2 * math.pi
    d = dim // 2
    t = temperature ** (2 * (torch.arange(d, device=device) // 2) / d)
    px, py = x[..., None] / t, y[..., None] / t
    px = torch.stack([px[..., 0::2].sin(), px[..., 1::2].cos()], -1).flatten(2)
    py = torch.stack([py[..., 0::2].sin(), py[..., 1::2].cos()], -1).flatten(2)
    return torch.cat([py, px], -1).reshape(h * w, dim)


def sine_pos_1d(n, dim, device, temperature=10000.0):
    pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(temperature) / dim))
    pe = torch.zeros(n, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class MLP(nn.Module):
    def __init__(self, d_in, d_hid, d_out, n_layers):
        super().__init__()
        dims = [d_in] + [d_hid] * (n_layers - 1) + [d_out]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = l(x) if i == len(self.layers) - 1 else F.relu(l(x))
        return x


class FusionLayer(nn.Module):
    """vision: self-attn -> cross-attn(speech) -> FFN; speech: self-attn -> cross-attn(vision) -> FFN (pre-norm)."""

    def __init__(self, d, heads, ffn, dropout):
        super().__init__()
        mha = lambda: nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.v_self, self.v_cross, self.s_self, self.s_cross = mha(), mha(), mha(), mha()
        self.v_ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.s_ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.vn1, self.vn2, self.vn3, self.vn_kv = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sn1, self.sn2, self.sn3, self.sn_kv = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, v, v_pos, s, s_pos):
        h = self.vn1(v)
        v = v + self.drop(self.v_self(h + v_pos, h + v_pos, h, need_weights=False)[0])
        h, s_in = self.vn2(v), self.sn_kv(s)
        v = v + self.drop(self.v_cross(h + v_pos, s_in + s_pos, s_in, need_weights=False)[0])
        v = v + self.drop(self.v_ffn(self.vn3(v)))
        h = self.sn1(s)
        s = s + self.drop(self.s_self(h + s_pos, h + s_pos, h, need_weights=False)[0])
        h, v_in = self.sn2(s), self.vn_kv(v)
        s = s + self.drop(self.s_cross(h + s_pos, v_in + v_pos, v_in, need_weights=False)[0])
        s = s + self.drop(self.s_ffn(self.sn3(s)))
        return v, s


class DecoderLayer(nn.Module):
    """DETR-style decoder layer: query self-attn -> cross-attn(vision) -> cross-attn(speech) -> FFN (pre-norm)."""

    def __init__(self, d, heads, ffn, dropout):
        super().__init__()
        mha = lambda: nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.q_self, self.q_vis, self.q_sp = mha(), mha(), mha()
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.n1, self.n2, self.n3, self.n4 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, q_pos, v, v_pos, s, s_pos):
        h = self.n1(q)
        q = q + self.drop(self.q_self(h + q_pos, h + q_pos, h, need_weights=False)[0])
        h = self.n2(q)
        q = q + self.drop(self.q_vis(h + q_pos, v + v_pos, v, need_weights=False)[0])
        h = self.n3(q)
        q = q + self.drop(self.q_sp(h + q_pos, s + s_pos, s, need_weights=False)[0])
        return q + self.drop(self.ffn(self.n4(q)))


class SRARef(nn.Module):
    def __init__(self, img_size=392, hubert_config="facebook/hubert-base-ls960", num_speech_tokens=32,
                 d_model=256, num_heads=8, ffn_dim=1024, dropout=0.1, fusion_layers=4, decoder_layers=4,
                 num_queries=20):
        super().__init__()
        d = self.d = d_model
        self.vis_enc = DINOv2ViT(img_size=img_size)
        self.lan_enc = SpeechEncoder(hubert_config=hubert_config, num_queries=num_speech_tokens)
        self.vis_proj = nn.Sequential(nn.Linear(768, d), nn.LayerNorm(d))
        self.sp_proj = nn.Sequential(nn.Linear(768, d), nn.LayerNorm(d))
        self.sp_order = nn.Parameter(torch.zeros(1, num_speech_tokens, d))
        self.pos_scale = nn.Parameter(torch.tensor(1.0))
        self.fusion = nn.ModuleList(FusionLayer(d, num_heads, ffn_dim, dropout) for _ in range(fusion_layers))
        self.v_norm, self.s_norm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.query_embed = nn.Embedding(num_queries, d)
        self.query_pos = nn.Embedding(num_queries, d)
        self.decoder = nn.ModuleList(DecoderLayer(d, num_heads, ffn_dim, dropout) for _ in range(decoder_layers))
        self.dec_norm = nn.LayerNorm(d)
        self.box_head = MLP(d, d, 4, 3)
        self.obj_head = nn.Linear(d, 1)
        self.utt_pool = nn.Linear(d, 1)
        self.ref_head = MLP(3 * d, d, 1, 3)

    @torch.no_grad()
    def forward(self, img, audio, audio_len):
        """img (B,3,H,W) ImageNet-normalised; audio (B,T); audio_len (B,).
        Returns boxes (B,N,4) xyxy in pixels of the input image and scores (B,N)."""
        B, _, H, W = img.shape
        patches = self.vis_enc(img)
        g = int(math.sqrt(patches.shape[1]))
        v = self.vis_proj(patches)
        v_pos = sine_pos_2d(g, g, self.d, img.device)[None].expand(B, -1, -1) * self.pos_scale
        s = self.sp_proj(self.lan_enc(audio, audio_len))
        K = s.shape[1]
        s_pos = (sine_pos_1d(K, self.d, img.device)[None] + self.sp_order[:, :K]).expand(B, -1, -1)
        for layer in self.fusion:
            v, s = layer(v, v_pos, s, s_pos)
        v, s = self.v_norm(v), self.s_norm(s)
        utt = (self.utt_pool(s).squeeze(-1).softmax(-1)[..., None] * s).sum(1)
        q = self.query_embed.weight[None].expand(B, -1, -1)
        q_pos = self.query_pos.weight[None].expand(B, -1, -1)
        for layer in self.decoder:
            q = layer(q, q_pos, v, v_pos, s, s_pos)
        h = self.dec_norm(q)
        boxes = self.box_head(h).sigmoid()
        obj = self.obj_head(h).squeeze(-1)
        uu = utt[:, None].expand(-1, h.shape[1], -1)
        ref = self.ref_head(torch.cat([h, uu, h * uu], -1)).squeeze(-1)
        score = ref.sigmoid() * obj.sigmoid().sqrt()
        boxes = box_cxcywh_to_xyxy(boxes) * boxes.new_tensor([W, H, W, H])
        boxes[..., 0::2] = boxes[..., 0::2].clamp(0, W)
        boxes[..., 1::2] = boxes[..., 1::2].clamp(0, H)
        return boxes, score
