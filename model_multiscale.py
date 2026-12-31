"""
跨尺度时空特征交互融合模型（U-STCFIF）。

结构：
    三路共享编码器 STEncoder（特征递进提取层 + 时空模式捕获层，带 U-Net 下采样/上采样跳连）
      → CrossScaleAttention（小时特征为 Query，天/周特征为 Key/Value，只在时间维计算注意力）
      → ScaleGate（门控单元动态判别各尺度重要性）
      → MultiScaleFusion（3×3/5×5/7×7 多尺度卷积 + 时间注意力 + 节点注意力）
      → 预测输出头（全连接/1×1 卷积输出多步预测）

消融开关：use_day / use_week / use_cross / fusion='progressive'|'add'
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import gcn


class STBlock(nn.Module):
    """时空模式捕获层：门控扩张卷积 + 图卷积 + 残差。时间维长度保持不变。"""

    def __init__(self, channels, supports_len, dropout, dilation=1, order=2):
        super().__init__()
        self.filter_conv = nn.Conv2d(channels, channels, (1, 3),
                                     padding=(0, dilation), dilation=(1, dilation))
        self.gate_conv = nn.Conv2d(channels, channels, (1, 3),
                                   padding=(0, dilation), dilation=(1, dilation))
        self.gconv = gcn(channels, channels, dropout, support_len=supports_len, order=order)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x, supports):
        residual = x
        f = torch.tanh(self.filter_conv(x))
        g = torch.sigmoid(self.gate_conv(x))
        h = self.gconv(f * g, supports)
        return self.bn(h + residual)


class STEncoder(nn.Module):
    """特征递进提取层：两级下采样 + 上采样跳连，构成 U-Net 式编码器。三路输入共享权重。"""

    def __init__(self, in_dim, channels, supports_len, dropout):
        super().__init__()
        self.start = nn.Conv2d(in_dim, channels, (1, 1))
        self.block1 = STBlock(channels, supports_len, dropout, dilation=1)
        self.block2 = STBlock(channels, supports_len, dropout, dilation=2)
        self.down = nn.Conv2d(channels, 2 * channels, (1, 2), stride=(1, 2))
        self.block3 = STBlock(2 * channels, supports_len, dropout, dilation=1)
        self.block4 = STBlock(2 * channels, supports_len, dropout, dilation=2)
        self.up = nn.ConvTranspose2d(2 * channels, channels, (1, 2), stride=(1, 2))
        self.merge = nn.Conv2d(2 * channels, channels, (1, 1))

    def forward(self, x, supports):
        x = self.start(x)
        shallow = self.block2(self.block1(x, supports), supports)      # (B, C, N, T)
        deep = self.down(shallow)                                     # (B, 2C, N, T/2)
        deep = self.block4(self.block3(deep, supports), supports)
        up = self.up(deep)                                            # (B, C, N, T)
        if up.size(3) != shallow.size(3):                             # 奇数长度兜底
            up = F.interpolate(up, size=shallow.shape[2:], mode='nearest')
        return F.relu(self.merge(torch.cat([shallow, up], dim=1)))


class TimeAttention(nn.Module):
    """在时间维做 QK^T 的注意力（token 数 = T，节点维不参与，避免 N^2 显存爆炸）。"""

    def __init__(self, channels):
        super().__init__()
        self.q = nn.Conv2d(channels, channels, (1, 1))
        self.k = nn.Conv2d(channels, channels, (1, 1))
        self.v = nn.Conv2d(channels, channels, (1, 1))
        self.proj = nn.Conv2d(channels, channels, (1, 1))
        self.scale = channels ** -0.5

    def forward(self, q_src, kv_src):
        b, c, n, t = q_src.shape
        q = self.q(q_src).permute(0, 2, 3, 1).reshape(b * n, t, c)
        k = self.k(kv_src).permute(0, 2, 3, 1).reshape(b * n, t, c)
        v = self.v(kv_src).permute(0, 2, 3, 1).reshape(b * n, t, c)
        att = torch.softmax(torch.bmm(q, k.transpose(1, 2)) * self.scale, dim=-1)
        out = torch.bmm(att, v).reshape(b, n, t, c).permute(0, 3, 1, 2)
        return self.proj(out), att


class CrossScaleAttention(nn.Module):
    """跨尺度注意力交互：以小时尺度为 Query，天、周尺度为 Key 与 Value。"""

    def __init__(self, channels):
        super().__init__()
        self.att_day = TimeAttention(channels)
        self.att_week = TimeAttention(channels)
        self.alpha_day = nn.Parameter(torch.tensor(0.5))
        self.alpha_week = nn.Parameter(torch.tensor(0.5))

    def forward(self, f_h, f_d, f_w):
        out = f_h
        if f_d is not None:
            a, _ = self.att_day(f_h, f_d)
            out = out + self.alpha_day * a
        if f_w is not None:
            a, _ = self.att_week(f_h, f_w)
            out = out + self.alpha_week * a
        return out


class ScaleGate(nn.Module):
    """门控混合：按各尺度特征的重要性动态生成逐通道权重。"""

    def __init__(self, channels, hidden=None):
        super().__init__()
        hidden = hidden or max(channels // 2, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels)
        )

    def forward(self, feats):
        pooled = torch.stack([f.mean(dim=(2, 3)) for f in feats], dim=1)   # (B, S, C)
        logits = self.mlp(pooled)                                          # (B, S, C)
        weights = torch.softmax(logits, dim=1)
        return weights


class MultiScaleFusion(nn.Module):
    """多尺度卷积（3/5/7）+ 时间注意力 + 节点注意力，渐进式融合。"""

    def __init__(self, channels, supports_len, dropout):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv2d(channels, channels, (1, k), padding=(0, k // 2), groups=channels)
            for k in (3, 5, 7)
        ])
        self.merge = nn.Conv2d(3 * channels, channels, (1, 1))
        self.temporal_att = TimeAttention(channels)
        self.node_att = gcn(channels, channels, dropout, support_len=supports_len)

    def forward(self, x, supports):
        multi = torch.cat([branch(x) for branch in self.branches], dim=1)
        multi = self.merge(multi)
        temporal, _ = self.temporal_att(multi, multi)
        fused = x + multi + temporal
        fused = self.node_att(fused, supports)
        return F.relu(fused + x)


class CrossScaleModel(nn.Module):
    def __init__(self, device, num_nodes, in_dim=2, seq_len=12, out_dim=12, channels=32,
                 dropout=0.3, supports=None, use_day=True, use_week=True, use_cross=True,
                 fusion='progressive', end_channels=256, embed_dim=10):
        super().__init__()
        self.use_day = use_day
        self.use_week = use_week
        self.use_cross = use_cross
        self.fusion_type = fusion

        self.static_supports = []
        if supports is not None:
            for i, s in enumerate(supports):
                self.register_buffer('support_%d' % i, s)
                self.static_supports.append(s)
        supports_len = len(self.static_supports) + 1

        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, embed_dim).to(device) * 0.01)
        self.nodevec2 = nn.Parameter(torch.randn(embed_dim, num_nodes).to(device) * 0.01)

        self.encoder = STEncoder(in_dim, channels, supports_len, dropout)
        self.cross = CrossScaleAttention(channels)
        self.gate = ScaleGate(channels)
        self.fusion = MultiScaleFusion(channels, supports_len, dropout)
        self.out1 = nn.Conv2d(channels, end_channels, (1, 1))
        self.out2 = nn.Conv2d(end_channels, out_dim, (1, 1))

    def _supports(self):
        adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
        return self.static_supports + [adp]

    def forward(self, x_h, x_d=None, x_w=None, return_gate=False):
        supports = self._supports()
        f_h = self.encoder(x_h, supports)

        f_d = None
        if self.use_day and x_d is not None:
            b, d = x_d.shape[0], x_d.shape[1]
            f_d = self.encoder(x_d.reshape(b * d, *x_d.shape[2:]), supports)
            f_d = f_d.reshape(b, d, *f_d.shape[1:]).mean(dim=1)

        f_w = None
        if self.use_week and x_w is not None:
            b, w = x_w.shape[0], x_w.shape[1]
            f_w = self.encoder(x_w.reshape(b * w, *x_w.shape[2:]), supports)
            f_w = f_w.reshape(b, w, *f_w.shape[1:]).mean(dim=1)

        if self.use_cross:
            f_h = self.cross(f_h, f_d, f_w)

        feats = [f_h] + [f for f in (f_d, f_w) if f is not None]
        if self.fusion_type == 'add':
            fused = torch.stack(feats, dim=0).mean(dim=0)
            weights = None
        else:
            weights = self.gate(feats)
            fused = sum(weights[:, i].unsqueeze(-1).unsqueeze(-1) * feats[i]
                        for i in range(len(feats)))

        if self.fusion_type == 'add':
            out = fused
        else:
            out = self.fusion(fused, supports)

        out = F.relu(self.out1(out))
        out = self.out2(out[..., -1:])          # (B, out_dim, N, 1)
        if return_gate:
            return out, weights
        return out
