"""U-Net: an ImageNet encoder that shrinks the photo, and a decoder that grows it back to a full-size mask."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CLASSES


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, encoder="efficientnet_b0", pretrained=True, weights_file=None):
        super().__init__()
        overlay = {"file": weights_file} if weights_file else None
        self.encoder = timm.create_model(encoder, features_only=True, pretrained=pretrained, pretrained_cfg_overlay=overlay)
        channels = self.encoder.feature_info.channels()[::-1]
        widths = [160, 96, 64, 32]
        inputs = [channels[0]] + widths[:-1]
        self.decoder = nn.ModuleList(block(i + s, w) for i, s, w in zip(inputs, channels[1:], widths))
        self.head = nn.Conv2d(widths[-1], len(CLASSES), 1)

    def forward(self, x):
        size = x.shape[-2:]
        *skips, y = self.encoder(x)
        for layer, skip in zip(self.decoder, reversed(skips)):
            y = layer(torch.cat([F.interpolate(y, size=skip.shape[-2:], mode="nearest"), skip], 1))
        return F.interpolate(self.head(y), size=size, mode="bilinear", align_corners=False)


def load(path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = UNet(saved["encoder"], pretrained=False).to(device).eval()
    model.load_state_dict(saved["model"])
    return model
