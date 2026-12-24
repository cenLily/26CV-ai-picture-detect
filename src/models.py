import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_rgb(x: torch.Tensor) -> torch.Tensor:
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def compute_npr(x: torch.Tensor) -> torch.Tensor:
    """Neighboring Pixel Relationships residual on raw [0, 1] images."""
    down = F.interpolate(x, scale_factor=0.5, mode="nearest")
    up = F.interpolate(down, size=x.shape[-2:], mode="nearest")
    return ((x - up) * 4.0).clamp(-4.0, 4.0)


def _build_srm_kernels(device, dtype):
    k1 = torch.tensor(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 1, -4, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=dtype,
        device=device,
    ) / 4.0
    k2 = torch.tensor(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=dtype,
        device=device,
    ) / 12.0
    k3 = torch.tensor(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 0, -1, 0],
            [0, 0, 0, 0, 0],
            [0, -1, 0, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=dtype,
        device=device,
    ) / 2.0
    base = torch.stack([k1, k2, k3], dim=0).unsqueeze(1)  # (3, 1, 5, 5)
    # Repeat for groups=3 -> (9, 1, 5, 5)
    return base.repeat(3, 1, 1, 1)


def compute_srm(x: torch.Tensor) -> torch.Tensor:
    """3 canonical symmetric 5x5 SRM high-pass filters applied per RGB channel (9 ch)."""
    w = _build_srm_kernels(x.device, x.dtype)
    out = F.conv2d(x, w, padding=2, groups=3)
    return (out * 8.0).clamp(-4.0, 4.0)


def apply_spectral_band_dropout(x: torch.Tensor, p: float = 0.40) -> torch.Tensor:
    """Randomly attenuate a radial frequency ring per sample on GPU (DC preserved)."""
    if p <= 0.0:
        return x
    b, _, h, w = x.shape
    device = x.device
    active = torch.rand(b, device=device) < p
    if not active.any():
        return x

    orig_dtype = x.dtype
    xf = x.float()
    spec = torch.fft.rfft2(xf, norm="ortho")

    fy = torch.fft.fftfreq(h, device=device).view(h, 1)
    fx = torch.fft.rfftfreq(w, device=device).view(1, spec.shape[-1])
    rad = torch.hypot(fy, fx).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W//2+1)

    r0 = torch.empty(b, 1, 1, 1, device=device).uniform_(0.08, 0.42)
    width = torch.empty(b, 1, 1, 1, device=device).uniform_(0.04, 0.12)
    alpha = torch.empty(b, 1, 1, 1, device=device).uniform_(0.0, 0.30)

    in_band = (rad >= r0) & (rad <= (r0 + width)) & (rad > 0.0)
    mask = torch.ones((b, 1, h, spec.shape[-1]), device=device, dtype=torch.float32)
    act_mask = active.view(b, 1, 1, 1)
    mask = torch.where(in_band & act_mask, alpha.expand_as(mask), mask)

    out = torch.fft.irfft2(spec * mask, s=(h, w), norm="ortho")
    return out.clamp(0.0, 1.0).to(orig_dtype)


class ResNet34NoStride(nn.Module):
    def __init__(self, use_npr: bool = False):
        super().__init__()
        self.use_npr = use_npr
        in_ch = 6 if use_npr else 3
        backbone = models.resnet34(weights=None)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, 1))

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        xn = normalize_rgb(x)
        inp = torch.cat([xn, compute_npr(x)], dim=1) if self.use_npr else xn
        h = self.stem(inp)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.avgpool(h).flatten(1)
        logits = self.head(h).squeeze(1)
        if return_feat:
            return logits, h
        return logits


class RealCentricLoss(nn.Module):
    """Asymmetric cosine compactness: pull Real toward EMA center, push Fake beyond margin."""

    def __init__(self, dim: int = 512, margin: float = 0.4, momentum: float = 0.95):
        super().__init__()
        self.margin = float(margin)
        self.momentum = float(momentum)
        self.register_buffer("center", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    def forward(self, feat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        z = F.normalize(feat.float(), dim=1)
        real_mask = y < 0.5
        fake_mask = y >= 0.5

        with torch.no_grad():
            if real_mask.any():
                batch_c = F.normalize(z[real_mask].mean(dim=0), dim=0)
                if not bool(self.initialized.item()):
                    self.center.copy_(batch_c)
                    self.initialized.fill_(True)
                else:
                    self.center.copy_(
                        F.normalize(self.momentum * self.center + (1.0 - self.momentum) * batch_c, dim=0)
                    )

        if not bool(self.initialized.item()):
            return feat.new_zeros(())

        cos_dist = 1.0 - (z * self.center.unsqueeze(0)).sum(dim=1)
        loss_real = cos_dist[real_mask].mean() if real_mask.any() else feat.new_zeros(())
        loss_fake = F.relu(self.margin - cos_dist[fake_mask]).mean() if fake_mask.any() else feat.new_zeros(())
        return loss_real + loss_fake


class ResNet50NoStride(nn.Module):
    def __init__(self, use_npr: bool = True):
        super().__init__()
        self.use_npr = use_npr
        in_ch = 6 if use_npr else 3
        backbone = models.resnet50(weights=None)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 1))

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        xn = normalize_rgb(x)
        inp = torch.cat([xn, compute_npr(x)], dim=1) if self.use_npr else xn
        h = self.stem(inp)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.avgpool(h).flatten(1)
        logits = self.head(h).squeeze(1)
        if return_feat:
            return logits, h
        return logits


class ResNet50Truncated(nn.Module):
    """Restricted-receptive-field ResNet50 truncated at layer2 or layer3 with hybrid spatial pooling."""

    is_truncated_spatial = True

    def __init__(self, stage: str = "layer2", use_npr: bool = True, use_srm: bool = False):
        super().__init__()
        assert stage in ("layer2", "layer3"), f"Unsupported stage: {stage}"
        self.stage = stage
        self.use_npr = use_npr
        self.use_srm = use_srm
        in_ch = 3 + (3 if use_npr else 0) + (9 if use_srm else 0)
        backbone = models.resnet50(weights=None)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3 if stage == "layer3" else None
        feat_ch = 1024 if stage == "layer3" else 512

        self.patch_head = nn.Sequential(
            nn.Dropout2d(0.15),
            nn.Conv2d(feat_ch, 1, kernel_size=1),
        )
        self.attn_head = nn.Sequential(
            nn.Conv2d(feat_ch, 64, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, return_patch_logits: bool = False):
        parts = [normalize_rgb(x)]
        if self.use_npr:
            parts.append(compute_npr(x))
        if self.use_srm:
            parts.append(compute_srm(x))
        inp = torch.cat(parts, dim=1)

        h = self.stem(inp)
        h = self.layer1(h)
        h = self.layer2(h)
        if self.layer3 is not None:
            h = self.layer3(h)

        patch_logits = self.patch_head(h).flatten(1)  # (B, N)
        attn_logits = self.attn_head(h).flatten(1)    # (B, N)
        attn = torch.softmax(attn_logits, dim=1)
        k = max(1, patch_logits.shape[1] // 4)
        top_mean = patch_logits.topk(k, dim=1).values.mean(dim=1)
        pooled = 0.4 * patch_logits.mean(dim=1) + 0.3 * (attn * patch_logits).sum(dim=1) + 0.3 * top_mean

        if return_patch_logits:
            return pooled, patch_logits
        return pooled


class FreqResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
            if stride != 1 or c_in != c_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.silu(out + self.skip(x), inplace=True)


class DenseNet121NPRSRM(nn.Module):
    """From-scratch DenseNet-121 with stride-1-preserving 15-ch [RGB, NPR, SRM] stem."""

    def __init__(self):
        super().__init__()
        dn = models.densenet121(weights=None)
        f = dn.features
        self.stem = nn.Sequential(
            nn.Conv2d(15, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.body = nn.Sequential(
            f.denseblock1,
            f.transition1,
            f.denseblock2,
            f.transition2,
            f.denseblock3,
            f.transition3,
            f.denseblock4,
            f.norm5,
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1024, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([normalize_rgb(x), compute_npr(x), compute_srm(x)], dim=1)
        h = F.silu(self.body(self.stem(inp)), inplace=True)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return self.head(h).squeeze(1)


class FreqYCbCrCNN(nn.Module):
    """Orthogonal 2D Fourier + YCbCr chroma residual CNN computed on GPU."""

    def __init__(self):
        super().__init__()
        win1d = torch.hann_window(128, periodic=False, dtype=torch.float32)
        self.register_buffer("hann", torch.outer(win1d, win1d).view(1, 1, 1, 128, 128), persistent=False)

        fy = torch.fft.fftshift(torch.fft.fftfreq(128)).float().view(128, 1).expand(128, 65)
        fx = torch.fft.rfftfreq(128).float().view(1, 65).expand(128, 65)
        rad = torch.hypot(fy, fx)
        coords = torch.stack([fy * 2.0, fx * 2.0, rad / 0.7072], dim=0).unsqueeze(0)  # (1, 3, 128, 65)
        self.register_buffer("coords", coords, persistent=False)

        rings = torch.clamp((rad / 0.7072 * 32.0).long(), 0, 31).reshape(-1)
        rmat = F.one_hot(rings, num_classes=32).float()  # (128*65, 32)
        rmat = rmat / rmat.sum(dim=0, keepdim=True).clamp_min(1.0)
        self.register_buffer("ring_mat", rmat, persistent=False)
        self.register_buffer("ring_idx", rings, persistent=False)

        self.cnn = nn.Sequential(
            nn.BatchNorm2d(15),
            nn.Conv2d(15, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            FreqResBlock(32, 64, stride=2),
            FreqResBlock(64, 128, stride=2),
            FreqResBlock(128, 192, stride=2),
            FreqResBlock(192, 256, stride=2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.stats_bn = nn.BatchNorm1d(12)
        self.head = nn.Sequential(
            nn.Linear(256 + 12, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    @staticmethod
    def _rgb_to_ycbcr(x: torch.Tensor) -> torch.Tensor:
        r, g, b = x[:, 0], x[:, 1], x[:, 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        return torch.stack([y, cb, cr], dim=1)

    @staticmethod
    def _pair_corrs(res: torch.Tensor) -> torch.Tensor:
        flat = res.flatten(2)  # (B, 3, N)
        flat = flat - flat.mean(dim=2, keepdim=True)
        std = flat.std(dim=2).clamp_min(1e-5)
        z = flat / std.unsqueeze(2)
        c01 = (z[:, 0] * z[:, 1]).mean(dim=1)
        c02 = (z[:, 0] * z[:, 2]).mean(dim=1)
        c12 = (z[:, 1] * z[:, 2]).mean(dim=1)
        return torch.stack([c01, c02, c12], dim=1)

    def _extract_features(self, x: torch.Tensor):
        xf = x.float()
        ycc = self._rgb_to_ycbcr(xf)
        res_rgb = xf - F.avg_pool2d(xf, 3, stride=1, padding=1, count_include_pad=False)
        res_ycc = ycc - F.avg_pool2d(ycc, 3, stride=1, padding=1, count_include_pad=False)

        rgb_corr = self._pair_corrs(res_rgb)
        ycc_corr = self._pair_corrs(res_ycc)
        flat_ycc = res_ycc.flatten(2)
        ch_std = flat_ycc.std(dim=2).clamp_min(1e-5)
        log_std = ch_std.log()
        peaked = flat_ycc.abs().mean(dim=2) / ch_std
        stats = torch.cat([rgb_corr, ycc_corr, log_std, peaked], dim=1)  # (B, 12)

        b = xf.size(0)
        # 4x4 non-overlapping 128x128 windows
        patches = res_ycc.unfold(2, 128, 128).unfold(3, 128, 128)  # (B, 3, 4, 4, 128, 128)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(b, 16, 3, 128, 128)
        patches = patches - patches.mean(dim=(-2, -1), keepdim=True)

        tex = patches[:, :, 0].std(dim=(-2, -1))  # (B, 16)
        spec = torch.fft.rfft2(patches * self.hann, norm="ortho")
        log_p = torch.fft.fftshift(torch.log1p(20.0 * (spec.real.square() + spec.imag.square())), dim=-2)

        mean_s = log_p.mean(dim=1)  # (B, 3, 128, 65)
        std_s = log_p.std(dim=1)
        order = torch.argsort(tex, dim=1)
        lo_idx = order[:, :4].view(b, 4, 1, 1, 1).expand(-1, -1, 3, 128, 65)
        hi_idx = order[:, -4:].view(b, 4, 1, 1, 1).expand(-1, -1, 3, 128, 65)
        contrast_s = torch.gather(log_p, 1, hi_idx).mean(dim=1) - torch.gather(log_p, 1, lo_idx).mean(dim=1)

        # Radial-band normalized relative spectrum (mean over 16 windows)
        ms_flat = mean_s.flatten(2)  # (B, 3, 128*65)
        ring_means = ms_flat @ self.ring_mat  # (B, 3, 32)
        rel_s = (ms_flat - ring_means[:, :, self.ring_idx]).view(b, 3, 128, 65).clamp(-6.0, 6.0)

        coords = self.coords.expand(b, -1, -1, -1)
        spec_map = torch.cat([mean_s, std_s, contrast_s, rel_s, coords], dim=1)  # (B, 15, 128, 65)
        return spec_map, stats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            spec_map, stats = self._extract_features(x)
        h = self.cnn(spec_map.to(dtype=next(self.cnn.parameters()).dtype))
        s = self.stats_bn(stats.to(dtype=h.dtype))
        return self.head(torch.cat([h, s], dim=1)).squeeze(1)


class Patch16ResNet18MIL(nn.Module):
    """Native 128x128 16-tile MIL detector with ResNet-18 backbone + [RGB, NPR, SRM]."""

    is_truncated_spatial = True

    def __init__(self, train_tiles: int = 8):
        super().__init__()
        self.train_tiles = train_tiles
        backbone = models.resnet18(weights=None)
        self.stem = nn.Sequential(
            nn.Conv2d(15, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.body = nn.Sequential(
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
            backbone.avgpool,
            nn.Flatten(),
        )
        self.patch_head = nn.Sequential(nn.Dropout(0.15), nn.Linear(512, 1))
        self.attn_head = nn.Sequential(nn.Linear(512, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor, return_patch_logits: bool = False):
        b = x.size(0)
        # Unfold into 16 non-overlapping 128x128 native tiles
        tiles = x.unfold(2, 128, 128).unfold(3, 128, 128)  # (B, 3, 4, 4, 128, 128)
        tiles = tiles.permute(0, 2, 3, 1, 4, 5).reshape(b, 16, 3, 128, 128)
        if self.training and self.train_tiles < 16:
            idx = torch.randperm(16, device=x.device)[:self.train_tiles]
            tiles = tiles[:, idx]
        k_tiles = tiles.size(1)
        flat = tiles.reshape(b * k_tiles, 3, 128, 128)
        inp = torch.cat([normalize_rgb(flat), compute_npr(flat), compute_srm(flat)], dim=1)
        feat = self.body(self.stem(inp))  # (B*K, 512)
        patch_logits = self.patch_head(feat).reshape(b, k_tiles)
        attn = torch.softmax(self.attn_head(feat).reshape(b, k_tiles), dim=1)
        topk = max(1, k_tiles // 4)
        top_mean = patch_logits.topk(topk, dim=1).values.mean(dim=1)
        pooled = 0.4 * patch_logits.mean(dim=1) + 0.3 * (attn * patch_logits).sum(dim=1) + 0.3 * top_mean
        if return_patch_logits:
            return pooled, patch_logits
        return pooled


class ConvNeXtTinyS1NPRSRM(nn.Module):
    """From-scratch ConvNeXt-Tiny with stride-1-preserving 15-ch [RGB, NPR, SRM] stem."""

    def __init__(self, drop_path_rate: float = 0.1):
        super().__init__()
        self.net = timm.create_model(
            "convnext_tiny",
            pretrained=False,
            num_classes=1,
            drop_path_rate=drop_path_rate,
        )
        self.net.stem[0] = nn.Sequential(
            nn.Conv2d(15, 48, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=2, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([normalize_rgb(x), compute_npr(x), compute_srm(x)], dim=1)
        return self.net(inp).squeeze(1)


class SEResNeXt50NPRSRM(nn.Module):
    """From-scratch SE-ResNeXt-50 (32x4d) with stride-1-preserving 15-ch [RGB, NPR, SRM] stem."""

    def __init__(self):
        super().__init__()
        backbone = timm.create_model("seresnext50_32x4d", pretrained=False, num_classes=1)
        self.stem = nn.Sequential(
            nn.Conv2d(15, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([normalize_rgb(x), compute_npr(x), compute_srm(x)], dim=1)
        h = self.stem(inp)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return self.head(h).squeeze(1)


class SEResNeXt50RGB(nn.Module):
    """From-scratch pure-RGB SE-ResNeXt-50 (32x4d) with stride-1-preserving 3-ch stem (no NPR/SRM)."""

    def __init__(self):
        super().__init__()
        backbone = timm.create_model("seresnext50_32x4d", pretrained=False, num_classes=1)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2048, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(normalize_rgb(x))
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return self.head(h).squeeze(1)


class DenseNet121RGB(nn.Module):
    """From-scratch pure-RGB DenseNet-121 with stride-1-preserving 3-ch stem (no NPR/SRM)."""

    def __init__(self):
        super().__init__()
        dn = models.densenet121(weights=None)
        f = dn.features
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.body = nn.Sequential(
            f.denseblock1,
            f.transition1,
            f.denseblock2,
            f.transition2,
            f.denseblock3,
            f.transition3,
            f.denseblock4,
            f.norm5,
        )
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1024, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.body(self.stem(normalize_rgb(x))), inplace=True)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return self.head(h).squeeze(1)


class ConvNeXtTinyScratch(nn.Module):
    def __init__(self, drop_path_rate: float = 0.2):
        super().__init__()
        self.net = timm.create_model(
            "convnext_tiny",
            pretrained=False,
            num_classes=1,
            drop_path_rate=drop_path_rate,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(normalize_rgb(x)).squeeze(1)


def build_model(name: str) -> nn.Module:
    if name == "resnet34_nostride":
        return ResNet34NoStride(use_npr=False)
    if name == "resnet34_npr":
        return ResNet34NoStride(use_npr=True)
    if name == "resnet50_npr":
        return ResNet50NoStride(use_npr=True)
    if name == "resnet50_rgb":
        return ResNet50NoStride(use_npr=False)
    if name == "resnet50_l2_npr":
        return ResNet50Truncated(stage="layer2", use_npr=True, use_srm=False)
    if name == "resnet50_l2_npr_srm":
        return ResNet50Truncated(stage="layer2", use_npr=True, use_srm=True)
    if name == "resnet50_l3_npr":
        return ResNet50Truncated(stage="layer3", use_npr=True, use_srm=False)
    if name == "resnet50_l3_npr_srm":
        return ResNet50Truncated(stage="layer3", use_npr=True, use_srm=True)
    if name == "densenet121_npr_srm":
        return DenseNet121NPRSRM()
    if name == "freq_ycbcr_cnn":
        return FreqYCbCrCNN()
    if name == "patch16_r18_npr_srm":
        return Patch16ResNet18MIL(train_tiles=8)
    if name == "convnext_tiny":
        return ConvNeXtTinyScratch(drop_path_rate=0.2)
    if name == "convnext_tiny_s1_npr_srm":
        return ConvNeXtTinyS1NPRSRM(drop_path_rate=0.1)
    if name == "seresnext50_npr_srm":
        return SEResNeXt50NPRSRM()
    if name == "seresnext50_rgb":
        return SEResNeXt50RGB()
    if name == "densenet121_rgb":
        return DenseNet121RGB()
    raise ValueError(f"Unknown model: {name}")
