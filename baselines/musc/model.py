"""MU-SC for VQA: one user sends the image, another the question.

Xie, Qin, Li, "Task-Oriented Multi-User Semantic Communications," IEEE JSAC 2022.
"""

import torch
import torch.nn as nn

from common.protocol import transmit
from common.text import PAD
from baselines.deepsc.channel_codec import ChannelDecoder, ChannelEncoder


class ImageSemanticEncoder(nn.Module):
    def __init__(self, d_model=512, in_chans=3):
        super().__init__()
        def block(i, o, stride):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o),
                nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o),
                nn.ReLU(inplace=True))
        self.net = nn.Sequential(
            block(in_chans, 64, 1), nn.MaxPool2d(2),
            block(64, 128, 1), nn.MaxPool2d(2),
            block(128, 256, 1), nn.MaxPool2d(2),
            block(256, d_model, 1), nn.AdaptiveAvgPool2d(1))
        self.out_dim = d_model

    def forward(self, img):
        return torch.flatten(self.net(img), 1)


class TextSemanticEncoder(nn.Module):
    """Bi-LSTM over the question, final hidden states concatenated"""

    def __init__(self, vocab_size, embed_dim=300, hidden=512, layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(embed_dim, hidden, layers, batch_first=True,
                            bidirectional=True)
        self.out_dim = 2 * hidden

    def forward(self, ids):
        _, (h, _) = self.lstm(self.embed(ids))
        return torch.cat([h[-2], h[-1]], dim=-1)


class MUSCVQA(nn.Module):
    def __init__(self, vocab_size=None, num_answers=None, symbol_dim=16,
                 d_fuse=1024, **_):
        super().__init__()
        self.symbol_dim = symbol_dim

        self.img_enc = ImageSemanticEncoder()
        self.txt_enc = TextSemanticEncoder(vocab_size)

        self.img_chan_enc = ChannelEncoder(self.img_enc.out_dim, symbol_dim)
        self.txt_chan_enc = ChannelEncoder(self.txt_enc.out_dim, symbol_dim)
        self.img_chan_dec = ChannelDecoder(symbol_dim, d_fuse)
        self.txt_chan_dec = ChannelDecoder(symbol_dim, d_fuse)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_fuse), nn.Linear(d_fuse, d_fuse), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(d_fuse, num_answers))

    def forward(self, batch, snr_db):
        img, q = batch
        ri = self.img_chan_dec(transmit(self.img_chan_enc(self.img_enc(img)), snr_db))
        rt = self.txt_chan_dec(transmit(self.txt_chan_enc(self.txt_enc(q)), snr_db))
        return self.classifier(ri * rt)

    def channel_uses(self):
        return 2 * self.symbol_dim // 2
