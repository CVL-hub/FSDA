import torch
import torch.nn as nn
import torch.fft
from matplotlib import pyplot as plt
import torch.nn.functional as F
import numpy as np

def visualize_freq_process_rgb_whole(img, mask, title_prefix=""):
    """
    可视化三通道图像整体频谱处理过程（不拆通道）。
    参数:
        img: (3, H, W) tensor，单个 RGB 图像
        mask: (H, W) tensor，频域掩码
    """
    C, H, W = img.shape
    assert C == 3, "只支持3通道RGB图像"

    # 计算每通道变换和重建
    mag_list = []
    masked_mag_list = []
    recon_channels = []

    for c in range(C):
        channel = img[c]

        ffted = torch.fft.fft2(channel)
        ffted_shift = torch.fft.fftshift(ffted)

        mag = torch.abs(ffted_shift)
        phase = torch.angle(ffted_shift)

        masked_mag = mag * mask + 1e-6 * (1 - mask)
        real = masked_mag * torch.cos(phase)
        imag = masked_mag * torch.sin(phase)
        combined = torch.complex(real, imag)

        recon = torch.fft.ifft2(torch.fft.ifftshift(combined)).real
        recon_channels.append(recon.unsqueeze(0))
        mag_list.append(torch.log(mag + 1e-6).unsqueeze(0))         # log显示
        masked_mag_list.append(torch.log(masked_mag + 1e-6).unsqueeze(0))

    img_disp = img.clone().detach().cpu()
    img_disp = (img_disp+1)/2
    # 合并为 RGB 图像
    original_img = img_disp.clamp(0, 1).permute(1, 2, 0).numpy()         # (H, W, 3)
    recon_img = torch.cat(recon_channels, dim=0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    mag_img = torch.cat(mag_list, dim=0).permute(1, 2, 0).cpu().numpy()
    masked_mag_img = torch.cat(masked_mag_list, dim=0).permute(1, 2, 0).cpu().numpy()

    # 标准化频谱可视化
    mag_img = (mag_img - mag_img.min()) / (mag_img.max() - mag_img.min() + 1e-8)
    masked_mag_img = (masked_mag_img - masked_mag_img.min()) / (masked_mag_img.max() - masked_mag_img.min() + 1e-8)

    # 显示
    fig, axs = plt.subplots(1, 5, figsize=(20, 4))
    axs[0].imshow(original_img)
    axs[0].set_title(f"{title_prefix}origin")
    axs[1].imshow(mag_img)
    axs[1].set_title("origin (log)")
    axs[2].imshow(mask.cpu(), cmap='jet')
    axs[2].set_title("Learnable Mask")
    axs[3].imshow(masked_mag_img)
    axs[3].set_title("masked")
    axs[4].imshow(recon_img)
    axs[4].set_title("rebuild image")

    for ax in axs:
        ax.axis('off')

    plt.tight_layout()
    plt.show()



class LearnableFreqMask(nn.Module):
    def __init__(self, height, width, init_ratio=0.2):
        super().__init__()
        self.height = height
        self.width = width

        y = torch.arange(height).view(height, 1).repeat(1, width)
        x = torch.arange(width).view(1, width).repeat(height, 1)
        center_x, center_y = height // 2, width // 2
        sigma = height * init_ratio

        gaussian_mask = torch.exp(-((x - center_y) ** 2 + (y - center_x) ** 2) / (2 * sigma ** 2))
        init_mask = torch.log(gaussian_mask / (1 - gaussian_mask + 1e-6) + 1e-6)  # to logit

        self.freq_mask_logit = nn.Parameter(init_mask)

    def forward(self):
        return torch.sigmoid(self.freq_mask_logit)  # shape: (H, W)

class FreqGuidedFusion(nn.Module):
    def __init__(self, height, width):
        super().__init__()
        self.height = height
        self.width = width
        self.visualize = False
        self.learnable_mask = LearnableFreqMask(height, width)

    def forward(self, img_s, img_q, mask_s):
        B, C, H, W = img_s.shape
        assert H == self.height and W == self.width, "Input size mismatch."
        output = []
        for b in range(B):
            channels = []
            for c in range(C):
                feat_s = img_s[b, c]
                m_s = mask_s[b]
                fg_s = feat_s * m_s
                bg_s = feat_s * (1 - m_s)

                fft_fg = torch.fft.fftshift(torch.fft.fft2(fg_s))
                fft_bg = torch.fft.fftshift(torch.fft.fft2(bg_s))
                mag_fg = torch.abs(fft_fg)
                mag_bg = torch.abs(fft_bg)
                mag_diff = torch.abs(mag_fg - mag_bg)  # (H, W)
                feat_q = img_q[b, c]
                fft_q = torch.fft.fftshift(torch.fft.fft2(feat_q))
                mag_q = torch.abs(fft_q)
                phase_q = torch.angle(fft_q)

                mag_diff_normalized = (mag_diff - mag_diff.min()) / (
                        mag_diff.max() - mag_diff.min() + 1e-6)
                mag_fused = mag_q * mag_diff_normalized
                # mag_fused = mag_q
                mask = self.learnable_mask()
                mag_fused = mag_fused * mask + 1e-6 * (1 - mask)

                real = mag_fused * torch.cos(phase_q)
                imag = mag_fused * torch.sin(phase_q)
                combined = torch.complex(real, imag)
                recon = torch.fft.ifft2(torch.fft.ifftshift(combined)).real
                channels.append(recon.unsqueeze(0))  # (1, H, W)

                # 👁️ 可视化部分（仅展示第一个通道）
            output.append(torch.cat(channels, dim=0).unsqueeze(0))  # (1, C, H, W)
            out_view = torch.cat(output,dim=0)
            if self.visualize and b == 0:
                self._visualize_single(img_q[b], mag_q,out_view[0])

        return torch.cat(output, dim=0)

    def _visualize_single(self, img_q, mag_diff, output):
        # img_q: [C, H, W] → [H, W, C]
        img_q_np = img_q.permute(1, 2, 0).detach().cpu().numpy()
        img_q_np = (img_q_np - img_q_np.min()) / (img_q_np.max() - img_q_np.min() + 1e-6)

        # output: [C, H, W] → [H, W, C]
        output_np = output.permute(1, 2, 0).detach().cpu().numpy()
        output_np = (output_np - output_np.min()) / (output_np.max() - output_np.min() + 1e-6)

        # mag_diff 是单通道，不变
        mag_diff_np = mag_diff.detach().cpu().numpy()

        fig, axs = plt.subplots(1, 3, figsize=(12, 4))

        axs[0].imshow(img_q_np)
        axs[0].set_title("Query Image (RGB)")

        axs[1].imshow(mag_diff_np, cmap='hot')
        axs[1].set_title("Magnitude Difference")

        axs[2].imshow(output_np)
        axs[2].set_title("Reconstructed Output (RGB)")

        for ax in axs:
            ax.axis('off')
        plt.tight_layout()
        plt.show()
