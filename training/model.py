"""Models for the extended AGRIFOLD classifier.

- vgg16_eca: the architecture of the AGRIFOLD paper (ESWA 2025) and of its public code:
  ImageNet VGG16 with an ECA module (k=3) after each of the 5 convolutional blocks and the VGG classifier
  with the last output replaced. It is the baseline.
- efficientnet_b0, mobilenet_v3_large: lightweight backbones for the comparison ("refined classifier").
- resnet50, efficientnet_v2_s, convnext_tiny (torchvision, ImageNet) and dinov2_vits14 (torch.hub, self-supervised):
  used for the backbone screening in centralised training.

gradcam() produces the activation map of the requested class. The heatmaps of the AGRIFOLD repository are the
channel mean of the last ECA, the same whatever the class: for transparency (AI Act) one needs to know which
region pushed towards which disease.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ECA(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020): channel weights from a 1D convolution on the
    global pooling, without dimensionality reduction."""

    def __init__(self, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)

    def forward(self, x):
        y = self.avg_pool(x)                                  # B, C, 1, 1
        y = self.conv(y.squeeze(-1).transpose(-1, -2))        # B, 1, C
        y = torch.sigmoid(y.transpose(-1, -2).unsqueeze(-1))  # B, C, 1, 1
        return x * y


# End of the 5 blocks of torchvision vgg16().features (index of the MaxPool + 1).
VGG16_BLOCK_ENDS = (5, 10, 17, 24, 31)


class VGG16ECA(nn.Module):
    def __init__(self, num_classes, pretrained=True, k_size=3, dropout=0.5):
        super().__init__()
        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        vgg = models.vgg16(weights=weights)
        layers, start = [], 0
        for end in VGG16_BLOCK_ENDS:
            layers += [*vgg.features[start:end], ECA(k_size)]
            start = end
        self.features = nn.Sequential(*layers)
        self.avgpool = vgg.avgpool  # 7x7: identity at 224 px, allows other resolutions
        self.classifier = vgg.classifier
        self.classifier[2].p = dropout
        self.classifier[5].p = dropout
        self.classifier[-1] = nn.Linear(4096, num_classes)

    def forward(self, x):
        x = self.avgpool(self.features(x))
        return self.classifier(torch.flatten(x, 1))

    def cam_layer(self):
        return self.features[-1]


class TorchvisionNet(nn.Module):
    """torchvision backbone with the last Linear replaced."""

    def __init__(self, name, num_classes, pretrained=True):
        super().__init__()
        W = models
        if name == "efficientnet_b0":
            self.net = models.efficientnet_b0(weights=W.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        elif name == "efficientnet_v2_s":
            self.net = models.efficientnet_v2_s(weights=W.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None)
        elif name == "mobilenet_v3_large":
            self.net = models.mobilenet_v3_large(weights=W.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        elif name == "convnext_tiny":
            self.net = models.convnext_tiny(weights=W.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        elif name == "resnet50":
            self.net = models.resnet50(weights=W.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)
            return
        else:
            raise ValueError(name)
        last = self.net.classifier[-1]
        self.net.classifier[-1] = nn.Linear(last.in_features, num_classes)

    def forward(self, x):
        return self.net(x)

    def cam_layer(self):
        if hasattr(self.net, "layer4"):  # resnet
            return self.net.layer4
        return self.net.features[-1]


class DINOv2Net(nn.Module):
    """DINOv2 ViT-S/14 (Oquab et al., 2023) from torch.hub, fully trainable. Linear classifier on the
    concatenation of the CLS token and the mean of the patch tokens, as in the DINOv2 linear evaluation. The patch
    tokens pass through an identity reshaped to B,C,h,w, so gradcam() works as for the CNNs."""

    def __init__(self, num_classes, pretrained=True, name="dinov2_vits14"):
        super().__init__()
        self.net = torch.hub.load("facebookresearch/dinov2", name, pretrained=pretrained)
        self.patch = self.net.patch_size
        self.cam = nn.Identity()
        self.head = nn.Linear(2 * self.net.embed_dim, num_classes)

    def forward(self, x):
        f = self.net.forward_features(x)
        cls, tok = f["x_norm_clstoken"], f["x_norm_patchtokens"]
        h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        grid = self.cam(tok.transpose(1, 2).reshape(tok.shape[0], -1, h, w))
        return self.head(torch.cat([cls, grid.mean(dim=(2, 3))], dim=1))

    def cam_layer(self):
        return self.cam


ARCHS = ("vgg16_eca", "resnet50", "efficientnet_b0", "efficientnet_v2_s", "mobilenet_v3_large", "convnext_tiny",
         "dinov2_vits14")


def build_model(arch, num_classes, pretrained=True):
    if arch == "vgg16_eca":
        return VGG16ECA(num_classes, pretrained=pretrained)
    if arch.startswith("dinov2"):
        return DINOv2Net(num_classes, pretrained=pretrained, name=arch)
    return TorchvisionNet(arch, num_classes, pretrained=pretrained)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def gradcam(model, x, target=None):
    """Grad-CAM on the last convolutional block. x: B,3,H,W normalised. target: class indices
    (default: the predicted class). Returns B,H,W maps in [0,1] and the classes used."""
    model.eval()
    store = {}

    def keep(module, inputs, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    hook = model.cam_layer().register_forward_hook(keep)
    try:
        with torch.enable_grad():
            logits = model(x.detach().requires_grad_(True))
            if target is None:
                target = logits.argmax(1)
            model.zero_grad()
            logits.gather(1, target.view(-1, 1)).sum().backward()
    finally:
        hook.remove()
    w = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    cam = cam / cam.flatten(1).amax(1).clamp_min(1e-8).view(-1, 1, 1)
    return cam.detach(), target
