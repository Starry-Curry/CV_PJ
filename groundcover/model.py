"""Randomly initialized U-Net with independent style and boundary ablations."""
import torch
from torch import nn
from torch.nn import functional as F

from .layout import CLASSES

EXPERIMENTS = ("baseline", "style", "edge", "full")


def conv_block(in_channels, out_channels):
    groups = min(8, out_channels // 4)
    while out_channels % groups:
        groups -= 1
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels), nn.ReLU(inplace=True),
    )


def mix_style(x):
    """Mix detached channel moments between distinct images of one source batch."""
    batch = x.shape[0]
    if batch < 2 or torch.rand(()).item() >= 0.5:
        return x
    values = x.float()
    var, mean = torch.var_mean(values, dim=(2, 3), unbiased=False, keepdim=True)
    mean, std = mean.detach(), (var + 1e-6).sqrt().detach()
    order = torch.randperm(batch, device=x.device)
    partner = torch.empty_like(order)
    partner[order] = order.roll(1)
    weight = torch.distributions.Beta(0.3, 0.3).sample((batch, 1, 1, 1)).to(x.device)
    mixed_mean = torch.lerp(mean[partner], mean, weight)
    mixed_std = torch.lerp(std[partner], std, weight)
    return ((values - mean) / std * mixed_std + mixed_mean).to(dtype=x.dtype)


class UNet(nn.Module):
    def __init__(self, experiment="baseline", width=32):
        super().__init__()
        if experiment not in EXPERIMENTS or width < 8 or width % 8:
            raise ValueError("Use a known experiment and a width divisible by 8")
        widths = [width * 2**i for i in range(5)]
        self.style = experiment in ("style", "full")
        self.encoders = nn.ModuleList(conv_block(source, target)
                                      for source, target in zip([3] + widths[:-1], widths))
        self.reductions = nn.ModuleList(nn.Conv2d(deep, skip, 1)
                                        for deep, skip in zip(widths[:0:-1], widths[-2::-1]))
        self.decoders = nn.ModuleList(conv_block(2 * skip, skip) for skip in widths[-2::-1])
        self.classifier = nn.Conv2d(width, len(CLASSES), 1)
        self.edge = nn.Conv2d(width, 1, 1) if experiment in ("edge", "full") else None

    def forward(self, x):
        skips = []
        for level, encoder in enumerate(self.encoders):
            if level:
                x = F.max_pool2d(x, 2)
            x = encoder(x)
            if level == 0 and self.style and self.training:
                x = mix_style(x)
            if level < len(self.decoders):
                skips.append(x)
        for reduce, decode, skip in zip(self.reductions, self.decoders, reversed(skips)):
            x = F.interpolate(reduce(x), size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decode(torch.cat([x, skip], dim=1))
        edge = self.edge(x).squeeze(1) if self.edge is not None else None
        return self.classifier(x), edge
