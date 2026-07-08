import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt
import math



class AdapterBlock(nn.Module):
    def __init__(self, prompt_channels=16, backbone_channels=1024,
                 proto_prompt_channels=16):
        super().__init__()
        self.prompt_channels = prompt_channels
        self.proto_proj = nn.Conv2d(backbone_channels, proto_prompt_channels, kernel_size=1)
        total_channels = backbone_channels + prompt_channels + proto_prompt_channels
        self.fuse = nn.Conv2d(total_channels, backbone_channels, kernel_size=1)

    def extract_proto_prompt(self, feat_s, mask_s, target_size):
        B, C, H, W = feat_s.shape
        if mask_s.dim() == 3:
            mask_s = mask_s.unsqueeze(1)
        elif mask_s.dim() == 4 and mask_s.shape[1] != 1:
            mask_s = mask_s.mean(dim=1, keepdim=True)
        mask_s = F.interpolate(mask_s, size=(H, W), mode='bilinear', align_corners=False)
        masked_feat = feat_s * mask_s
        sum_feat = masked_feat.sum(dim=(2, 3), keepdim=True)
        area = mask_s.sum(dim=(2, 3), keepdim=True) + 1e-5
        proto = sum_feat / area  # [B, C, 1, 1]
        proto = proto.expand(-1, -1, target_size[0], target_size[1])
        proto = self.proto_proj(proto)
        return proto

    def compute_mask_center(self, mask):
        """
        输入: mask (B, 1, H, W)，值在 [0,1]
        输出: center (B, 1, 2)，值为 (cx, cy)，float 格式
        """
        B, _, H, W = mask.shape
        device = mask.device

        # 创建坐标网格
        y_grid = torch.linspace(0, H - 1, H, device=device).view(1, H, 1).expand(B, H, W)
        x_grid = torch.linspace(0, W - 1, W, device=device).view(1, 1, W).expand(B, H, W)

        m = mask[:, 0]  # (B, H, W)
        m_sum = m.sum(dim=(1, 2), keepdim=True) + 1e-6

        cx = (x_grid * m).sum(dim=(1, 2), keepdim=True) / m_sum  # (B, 1, 1)
        cy = (y_grid * m).sum(dim=(1, 2), keepdim=True) / m_sum  # (B, 1, 1)

        center = torch.cat([cx, cy], dim=2)  # (B, 1, 2)
        return center

    def compute_multi_center_gauss(self, center_s, H, W, B,sigma):
        device, dtype = center_s.device, center_s.dtype
        eps = 1e-6

        y = torch.arange(H, device=device, dtype=dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        x = torch.arange(W, device=device, dtype=dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        sigma = min(H, W) /sigma
        gauss_sum = torch.zeros(B, 1, H, W, device=device, dtype=dtype)

        for b in range(B):
            for k in range(center_s.shape[1]):
                cx, cy = center_s[b, k]
                dist2 = (y[b] - cy) ** 2 + (x[b] - cx) ** 2
                gauss = torch.exp(-dist2 / (2 * sigma ** 2))  # [1,1,H,W]
                gauss_sum[b] += gauss

        gmin, gmax = gauss_sum.amin((2, 3), keepdim=True), gauss_sum.amax((2, 3), keepdim=True)
        return (gauss_sum - gmin) / (gmax - gmin + eps)  # [B,1,H,W]

    def forward(self, x, feat_s=None, mask_s=None, center_s=None,sigma=None):
        B, C, H, W = x.shape
        device, dtype = x.device, x.dtype

        # -------- 高斯提示 from SIFT center --------
        if center_s is not None:
            if isinstance(center_s, list):
                center_s = [[(int(x / 2), int(y / 2)) for (x, y) in sample] for sample in center_s]
                center_s = torch.tensor(center_s, device=device, dtype=dtype)
            gauss_from_centers = self.compute_multi_center_gauss(center_s, H, W, B,sigma)
        else:
            gauss_from_centers = torch.zeros(B, 1, H, W, device=device, dtype=dtype)

        # -------- 高斯提示 from support mask（几何中心） --------
        if mask_s is not None:
            if mask_s.dim() == 3:
                mask_s = mask_s.unsqueeze(1)  # (B, 1, H, W)
            mask_s = F.interpolate(mask_s, size=(H, W), mode='bilinear', align_corners=False)
            center_from_mask = self.compute_mask_center(mask_s)  # 返回 (B, 1, 2)，最后一维是 (cx, cy)
            gauss_from_mask = self.compute_multi_center_gauss(center_from_mask, H, W, B,sigma)
        else:
            gauss_from_mask = torch.zeros(B, 1, H, W, device=device, dtype=dtype)

        # -------- 融合高斯提示（移动平均） --------
        beta = 0.5  # 融合系数
        gauss_prompt = beta * gauss_from_centers + (1-beta) * gauss_from_mask
        prompt_center = gauss_prompt.repeat(1, self.prompt_channels, 1, 1)

        # 4. 原型提示
        if feat_s is not None and mask_s is not None:
            proto_prompt = self.extract_proto_prompt(feat_s, mask_s, (H, W))
        else:
            proto_prompt = torch.zeros(B, self.proto_proj.out_channels, H, W, device=device, dtype=dtype)

        # 5. 融合
        fused = torch.cat([x, prompt_center, proto_prompt], dim=1)
        out = self.fuse(fused)
        return x + out


class ImageEncoder(nn.Module):
    def __init__(self, backbone, *args, **kwargs):
        super().__init__()
        self.backbone = backbone
        self.prompt = AdapterBlock(prompt_channels=16, backbone_channels=128)
        self.feature_maps = None
        self.gradients = None

    def forward(self, x,img_s,mask_s,center_s=None,sigma=6):
        with torch.no_grad():
            x = self.backbone.conv1(x)
            feat_s = self.backbone.conv1(img_s)
        x = self.prompt(x,feat_s,mask_s,center_s,sigma)
        with torch.no_grad():
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)
            x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        return x