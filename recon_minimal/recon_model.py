import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class WSiLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(4.0 * x) * x


class WSiLUChunkAdd(nn.Module):
    def __init__(self):
        super().__init__()
        self.silu = WSiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.silu(x).chunk(2, 1)
        return x1 + x2


class DepthConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, shortcut: bool = False, force_adaptor: bool = False):
        super().__init__()
        self.adaptor = None
        if in_ch != out_ch or force_adaptor:
            self.adaptor = nn.Conv2d(in_ch, out_ch, 1)
        self.shortcut = shortcut
        self.dc = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1),
            WSiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch),
            nn.Conv2d(out_ch, out_ch, 1),
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(out_ch, out_ch * 4, 1),
            WSiLUChunkAdd(),
            nn.Conv2d(out_ch * 2, out_ch, 1),
        )

    def forward(self, x: torch.Tensor, quant_step: torch.Tensor | None = None) -> torch.Tensor:
        if self.adaptor is not None:
            x = self.adaptor(x)
        out = self.dc(x) + x
        out = self.ffn(out) + out
        if self.shortcut:
            out = out + x
        if quant_step is not None:
            out = out * quant_step
        return out


def depth_to_space(x: torch.Tensor, block_size: int) -> torch.Tensor:
    c, h, w = x.shape[-3:]
    s = block_size ** 2
    outer_dims = x.shape[:-3]
    x = x.view(-1, block_size, block_size, c // s, h, w)
    x = x.permute(0, 3, 4, 1, 5, 2)
    x = x.contiguous().view(*outer_dims, c // s, h * block_size, w * block_size)
    return x


class Upsampler(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        dim_out = dim * 4
        self.conv1 = nn.Conv2d(dim, dim_out, (3, 3), padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        return depth_to_space(out, block_size=2)


class AdaptiveGroupNorm(nn.Module):
    def __init__(self, z_channel: int, in_filters: int, num_groups: int = 32, eps: float = 1e-6):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=in_filters, eps=eps, affine=False)
        self.gamma = nn.Linear(z_channel, in_filters)
        self.beta = nn.Linear(z_channel, in_filters)
        self.eps = eps

    def forward(self, x: torch.Tensor, quantizer: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = x.shape
        scale = rearrange(quantizer, "b c h w -> b c (h w)")
        scale = scale.var(dim=-1) + self.eps
        scale = scale.sqrt()
        scale = self.gamma(scale).view(batch, channels, 1, 1)

        bias = rearrange(quantizer, "b c h w -> b c (h w)")
        bias = bias.mean(dim=-1)
        bias = self.beta(bias).view(batch, channels, 1, 1)

        x = self.gn(x)
        return scale * x + bias


class StageBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, num_blocks: int):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.norms = nn.ModuleList()
        current_ch = in_ch
        for idx in range(num_blocks):
            self.blocks.append(DepthConvBlock(current_ch, out_ch))
            if idx < num_blocks - 1:
                self.norms.append(nn.GroupNorm(32, out_ch, eps=1e-6))
            current_ch = out_ch

    def forward(self, x: torch.Tensor, quant_step: torch.Tensor | None = None) -> torch.Tensor:
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx < len(self.norms):
                x = self.norms[idx](x)
        if quant_step is not None:
            x = x * quant_step
        return x


class Decoder(nn.Module):
    def __init__(
        self,
        *,
        ch: int,
        out_ch: int,
        in_channels: int,
        num_res_blocks: int,
        z_channels: int,
        ch_mult=(1, 1, 2, 2, 4),
        resolution: int,
        double_z: bool = False,
    ) -> None:
        super().__init__()
        del out_ch, in_channels, num_res_blocks, resolution, double_z
        self.num_blocks = len(ch_mult)
        block_in = ch * ch_mult[self.num_blocks - 1]
        g_ch_recon = 320
        g_ch_src_d = 3 * 8 * 8

        self.conv_in = nn.Conv2d(z_channels, block_in, kernel_size=3, padding=1)
        self.ada1 = AdaptiveGroupNorm(z_channels, block_in)
        self.stage1 = StageBlock(block_in, block_in, num_blocks=4)
        self.ada2 = AdaptiveGroupNorm(z_channels, block_in)
        self.stage2 = StageBlock(block_in, block_in, num_blocks=4)
        self.ada3 = AdaptiveGroupNorm(z_channels, block_in)
        self.upsample = Upsampler(block_in)
        self.stage3 = StageBlock(block_in, g_ch_recon, num_blocks=4)
        self.ada4 = AdaptiveGroupNorm(z_channels, g_ch_recon)
        self.stage4 = StageBlock(g_ch_recon, g_ch_recon, num_blocks=4)
        self.ada_final = AdaptiveGroupNorm(z_channels, g_ch_recon)
        self.head = nn.Conv2d(g_ch_recon, g_ch_src_d, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, quant_step: torch.Tensor | None = None) -> torch.Tensor:
        out = self.conv_in(x)
        out = self.ada1(out, x)
        out = self.stage1(out)
        out = self.ada2(out, x)
        out = self.stage2(out)
        out = self.ada3(out, x)
        out = self.upsample(out)
        out = self.stage3(out)
        out = self.ada4(out, x)
        out = self.stage4(out, quant_step)
        out = self.ada_final(out, x)
        out = self.head(out)
        out = F.pixel_shuffle(out, 8)
        return torch.clamp(out, -1.0, 1.0)


class PretrainedReconWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = Decoder(
            ch=128,
            out_ch=3,
            in_channels=18,
            num_res_blocks=2,
            z_channels=18,
            ch_mult=(1, 1, 2, 2, 4),
            resolution=256,
        )

    def forward(self, x: torch.Tensor, quant_step: torch.Tensor | None = None) -> torch.Tensor:
        return self.decoder(x, quant_step)


class ReconOnlyModel(nn.Module):
    """
    Minimal recon-only inference module extracted from the I-frame decode tail.

    Input:
        codeword_soft: [1, 18, H, W]
        qp: int or scalar tensor

    Internal:
        q_recon = q_scale_recon[qp]

    Output:
        x_hat: [1, 3, H*16, W*16] for the current 512x256 setup
    """

    def __init__(self, qp_num: int = 10):
        super().__init__()
        # Keep the original module name so we can directly reuse state_dict keys
        # exported from the full DMCI model.
        self.recon_generation_net = PretrainedReconWrapper()
        self.q_scale_recon = nn.Parameter(torch.ones((qp_num, 320, 1, 1)))

    def _select_q_recon(self, qp: int | torch.Tensor) -> torch.Tensor:
        if isinstance(qp, torch.Tensor):
            if qp.numel() != 1:
                raise ValueError("qp tensor must be a scalar")
            qp_index = int(qp.item())
        else:
            qp_index = int(qp)
        return self.q_scale_recon[qp_index:qp_index + 1, :, :, :]

    def forward(self, codeword_soft: torch.Tensor, qp: int | torch.Tensor = 0) -> torch.Tensor:
        q_recon = self._select_q_recon(qp)
        return self.recon_generation_net(codeword_soft, q_recon)


def build_model() -> ReconOnlyModel:
    return ReconOnlyModel()
