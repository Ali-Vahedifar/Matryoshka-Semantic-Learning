"""DeepSC for text reconstruction.

Xie, Qin, Li, Juang, "Deep Learning Enabled Semantic Communication Systems," IEEE TSP 2021.
github.com/13274086/DeepSC
"""

import math

import torch
import torch.nn as nn

from common.protocol import transmit
from common.text import END, PAD, START
from baselines.deepsc.channel_codec import ChannelDecoder, ChannelEncoder, sinusoid_table


class DeepSCText(nn.Module):
    AUTOREGRESSIVE = True

    def __init__(self, vocab_size, d_model=128, num_layers=4, num_heads=8,
                 dff=512, dropout=0.1, symbol_dim=16, max_len=32, **_):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.symbol_dim = symbol_dim

        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.register_buffer("pos", sinusoid_table(max_len, d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model, num_heads, dff, dropout, batch_first=True,
            norm_first=True, activation="relu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)

        self.chan_enc = ChannelEncoder(d_model, symbol_dim)
        self.chan_dec = ChannelDecoder(symbol_dim, d_model, dff)

        dec_layer = nn.TransformerDecoderLayer(
            d_model, num_heads, dff, dropout, batch_first=True,
            norm_first=True, activation="relu")
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def encode(self, ids):
        x = self.embed(ids) * math.sqrt(self.d_model)
        x = x + self.pos[:, : ids.size(1)].type_as(x)
        return self.encoder(x, src_key_padding_mask=(ids == PAD))

    def through_channel(self, tokens, snr_db):
        return self.chan_dec(transmit(self.chan_enc(tokens), snr_db))

    def decode(self, recv, tgt_in):
        x = self.embed(tgt_in) * math.sqrt(self.d_model)
        x = x + self.pos[:, : tgt_in.size(1)].type_as(x)
        mask = nn.Transformer.generate_square_subsequent_mask(
            tgt_in.size(1), device=tgt_in.device)
        h = self.decoder(x, recv, tgt_mask=mask)
        return self.head(h)

    def forward(self, ids, snr_db, tgt_in):
        return self.decode(self.through_channel(self.encode(ids), snr_db), tgt_in)

    @torch.no_grad()
    def generate(self, ids, snr_db):
        recv = self.through_channel(self.encode(ids), snr_db)
        b = ids.size(0)
        out = torch.full((b, 1), START, dtype=torch.long, device=ids.device)
        done = torch.zeros(b, dtype=torch.bool, device=ids.device)
        for _ in range(self.max_len - 1):
            nxt = self.decode(recv, out)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            out = torch.cat([out, nxt.unsqueeze(1)], dim=1)
            done = done | (nxt == END)
            if bool(done.all()):
                break
        return out[:, 1:]

    def channel_uses(self):
        return self.max_len * self.symbol_dim // 2
