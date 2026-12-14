"""
ResNet-18 / ResNet-50 untuk citra kecil (28x28), replikasi dari repo resmi
MedMNIST/experiments (MedMNIST2D/models.py, diadaptasi dari kuangliu/pytorch-cifar).

Perbedaan dengan ResNet torchvision (ImageNet):
  conv1 3x3 stride 1 tanpa maxpool, supaya input 28x28 tidak menyusut terlalu cepat.

Tambahan untuk eksperimen (default MATI, sehingga perilaku = kode resmi):
  use_se   : blok Squeeze-and-Excitation (SE) di setiap residual block
  use_cbam : blok CBAM (channel + spatial attention) di posisi yang sama dengan SE
  dropout  : Dropout sebelum layer linear terakhir
  load_imagenet_weights() : memuat bobot ImageNet torchvision ke layer1..layer4
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (Hu et al., 2018)."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1).flatten(1)
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(w))))
        return x * w.view(x.size(0), -1, 1, 1)


class ChannelAttention(nn.Module):
    """Channel attention CBAM: avg-pool dan max-pool lewat MLP bersama, lalu sigmoid."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)  # sama dengan SEBlock agar sebanding
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )

    def forward(self, x):
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1).flatten(1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1).flatten(1))
        w = torch.sigmoid(avg + mx)
        return x * w.view(x.size(0), -1, 1, 1)


class SpatialAttention(nn.Module):
    """Spatial attention CBAM: rerata dan maksimum antar channel, konvolusi 7x7, sigmoid."""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        w = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * w


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (Woo et al., 2018): channel lalu spatial."""

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.spatial(self.channel(x))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, use_se=False, use_cbam=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.se = SEBlock(planes) if use_se else nn.Identity()
        self.cbam = CBAMBlock(planes) if use_cbam else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.cbam(out)
        out += self.shortcut(x)
        return F.relu(out)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, use_se=False, use_cbam=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)
        self.se = SEBlock(self.expansion * planes) if use_se else nn.Identity()
        self.cbam = CBAMBlock(self.expansion * planes) if use_cbam else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = self.se(out)
        out = self.cbam(out)
        out += self.shortcut(x)
        return F.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, in_channels=1, num_classes=2, use_se=False, dropout=0.0,
                 use_cbam=False):
        super().__init__()
        if use_se and use_cbam:
            raise ValueError("SE dan CBAM tidak boleh aktif bersamaan (satu faktor per eksperimen)")
        self.in_planes = 64
        self.use_se = use_se
        self.use_cbam = use_cbam

        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s, use_se=self.use_se, use_cbam=self.use_cbam))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.dropout(out)
        return self.linear(out)


def ResNet18(in_channels, num_classes, use_se=False, dropout=0.0, use_cbam=False):
    return ResNet(BasicBlock, [2, 2, 2, 2], in_channels, num_classes, use_se, dropout, use_cbam)


def ResNet50(in_channels, num_classes, use_se=False, dropout=0.0, use_cbam=False):
    return ResNet(Bottleneck, [3, 4, 6, 3], in_channels, num_classes, use_se, dropout, use_cbam)


def load_imagenet_weights(model, model_flag):
    """Salin bobot ImageNet torchvision ke ResNet kecil.

    conv1 (7x7 vs 3x3) dan fc (jumlah kelas berbeda) tidak disalin.
    Nama 'downsample' di torchvision = 'shortcut' di model ini.
    Blok SE / CBAM (bila ada) tetap diinisialisasi acak.
    """
    from torchvision.models import resnet18, resnet50, ResNet18_Weights, ResNet50_Weights

    if model_flag == "resnet18":
        src = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).state_dict()
    else:
        src = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).state_dict()

    dst = model.state_dict()
    loaded = 0
    for k, v in src.items():
        if not k.startswith("layer"):
            continue
        k2 = k.replace("downsample", "shortcut")
        if k2 in dst and dst[k2].shape == v.shape:
            dst[k2] = v
            loaded += 1
    model.load_state_dict(dst)
    return loaded
