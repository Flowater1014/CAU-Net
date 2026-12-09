import torch
from torch import nn
import torch.nn.functional as F
from src.complexLayers import ComplexUpsample2
from src.complexLayers import ComplexAdaptiveAvgPool2d, ComplexAdaptiveMaxPool2d
from src.complexLayers import ComplexConv2d, ComplexReLU, ComplexSigmoid
from src.complexLayers import ComplexConvTranspose2d


class CAUNet_amp_phs(nn.Module):
    """Unfolding model with separate real amplitude and phase regularizers."""
    def __init__(self, fold_iters=7):
        super(CAUNet_amp_phs, self).__init__()
        self.fold_iters = fold_iters
        self.denoiser_amp = RealUNet(1, 1)
        self.denoiser_phs = RealUNet(1, 1)

    def ASM_forward(self, obj, TF):
        objFT = torch.fft.fftshift(torch.fft.fft2(obj))
        propfield = torch.fft.ifft2(torch.fft.ifftshift(objFT * TF))
        return propfield

    def ASM_backward(self, propfield, TF):
        objFT = torch.fft.fftshift(torch.fft.fft2(propfield))
        obj = torch.fft.ifft2(torch.fft.ifftshift(objFT * torch.conj(TF)))
        return obj

    def forward(self, y, TF_hat):
        x = torch.ones_like(y)
        for i in range(self.fold_iters):
            z_hat = self.ASM_forward(x, TF_hat)
            x_hat = self.ASM_backward(y * torch.exp(1j * torch.angle(z_hat)), TF_hat)
            x_amp = self.denoiser_amp(torch.abs(x_hat).float())
            x_phase = self.denoiser_phs(torch.angle(x_hat).float())
            x = x_amp * torch.exp(1j * x_phase)
        y_rec = torch.abs(self.ASM_forward(x, TF_hat))
        return x, y_rec


class CAUNet_re_im(nn.Module):
    """Unfolding model with separate real and imaginary regularizers."""
    def __init__(self, fold_iters=7):
        super(CAUNet_re_im, self).__init__()
        self.fold_iters = fold_iters
        self.denoiser_re = RealUNet(1, 1)
        self.denoiser_im = RealUNet(1, 1)

    def ASM_forward(self, obj, TF):
        objFT = torch.fft.fftshift(torch.fft.fft2(obj))
        propfield = torch.fft.ifft2(torch.fft.ifftshift(objFT * TF))
        return propfield

    def ASM_backward(self, propfield, TF):
        objFT = torch.fft.fftshift(torch.fft.fft2(propfield))
        obj = torch.fft.ifft2(torch.fft.ifftshift(objFT * torch.conj(TF)))
        return obj

    def forward(self, y, TF_hat):
        x = torch.ones_like(y)
        for i in range(self.fold_iters):
            z_hat = self.ASM_forward(x, TF_hat)
            x_hat = self.ASM_backward(y * torch.exp(1j * torch.angle(z_hat)), TF_hat)
            x_re = self.denoiser_re(torch.real(x_hat).float())
            x_im = self.denoiser_im(torch.imag(x_hat).float())
            x = torch.complex(x_re, x_im)
        y_rec = torch.abs(self.ASM_forward(x, TF_hat))
        return x, y_rec


class CAUNet_no_attention(nn.Module):
    """CAU-Net with a complex regularizer and no attention."""
    def __init__(self, fold_iters=7):
        super(CAUNet_no_attention, self).__init__()
        self.fold_iters = fold_iters
        self.denoiser = ComplexUNet(1, 1)

    def ASM_forward(self, obj, TF):
        objFT = torch.fft.fftshift(torch.fft.fft2(obj))
        propfield = torch.fft.ifft2(torch.fft.ifftshift(objFT * TF))
        return propfield

    def ASM_backward(self, propfield, TF):
        objFT = torch.fft.fftshift(torch.fft.fft2(propfield))
        obj = torch.fft.ifft2(torch.fft.ifftshift(objFT * torch.conj(TF)))
        return obj

    def forward(self, y, TF_hat):
        x = torch.ones_like(y)
        for i in range(self.fold_iters):
            z_hat = self.ASM_forward(x, TF_hat)
            x_hat = self.ASM_backward(y * torch.exp(1j * torch.angle(z_hat)), TF_hat)
            x = self.denoiser(x_hat)
        y_rec = torch.abs(self.ASM_forward(x, TF_hat))
        return x, y_rec


class CAUNet(nn.Module):
    """Complex attention unfolding network for single-shot phase retrieval."""
    def __init__(self, fold_iters=7, ratio=8):
        super(CAUNet, self).__init__()

        self.fold_iters = fold_iters
        self.denoiser   = ComplexAttentionUNet(1, 1, ratio)          # Complex RealUNet model

    def ASM_forward(self, obj, TF):
        objFT = torch.fft.fftshift(torch.fft.fft2(obj))
        propfield = torch.fft.ifft2(torch.fft.ifftshift(objFT*TF))

        return propfield

    def ASM_backward(self, propfield, TF):
        objFT = torch.fft.fftshift(torch.fft.fft2(propfield))
        obj = torch.fft.ifft2(torch.fft.ifftshift(objFT*torch.conj(TF)))

        return obj

    def forward(self, y, TF_hat):
        x = torch.ones_like(y)

        for i in range(self.fold_iters):
            z_hat = self.ASM_forward(x, TF_hat)
            x_hat = self.ASM_backward(y * torch.exp(1j * torch.angle(z_hat)), TF_hat)
            x = self.denoiser(x_hat)

        y_rec = torch.abs(self.ASM_forward(x, TF_hat))

        return x, y_rec


class RealUNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(RealUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)


        self.up1 = Up(256, 128, bilinear)
        self.up2 = Up(128, 64, bilinear)
        self.up3 = Up(64, 32, bilinear)

        self.outc = OutConv(32, n_classes)

    def forward(self, x):
        x_input = x.clone()
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)

        logits = self.outc(x) + x_input
        return logits


class DoubleConv(nn.Module):
    """Two convolutions with ReLU activations."""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),

            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Up(nn.Module):
    """Upsample and fuse encoder features."""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()


        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Match spatial dimensions before concatenating the skip features.
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class BlurPool(nn.Module):
    def __init__(self, channels, stride=2):
        super().__init__()
        # Normalized binomial low-pass kernel.
        kernel = torch.tensor([
            [1, 4, 6, 4, 1],
            [4,16,24,16, 4],
            [6,24,36,24, 6],
            [4,16,24,16, 4],
            [1, 4, 6, 4, 1]
        ], dtype=torch.float32)
        kernel = kernel / kernel.sum()

        self.register_buffer('weight', kernel[None,None,:,:].repeat(channels,1,1,1))
        self.stride = stride
        self.channels = channels

    def forward(self, x):
        return F.conv2d(x, self.weight, stride=self.stride, padding=2, groups=self.channels)


class Down(nn.Module):
    """Anti-aliased downscaling: blur + conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.blurpool = BlurPool(in_channels, stride=2)
        self.double_conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        x = self.blurpool(x)
        x = self.double_conv(x)
        return x


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class ComplexAttentionUNet(nn.Module):
    """Complex U-Net with channel and spatial attention at the bottleneck."""
    def __init__(self, n_channels, n_classes, ratio, bilinear=False):
        super(ComplexAttentionUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = ComplexDoubleConv(n_channels, 32)
        self.down1 = ComplexDown(32, 64)
        self.down2 = ComplexDown(64, 128)
        self.down3 = ComplexDown(128, 256)
        self.cbam_block = ComplexCBAM(in_channels=256, ratio=ratio)


        self.up1 = ComplexUp(256, 128, bilinear)
        self.up2 = ComplexUp(128, 64, bilinear)
        self.up3 = ComplexUp(64, 32, bilinear)

        self.outc = ComplexOutConv(32, n_classes)


    def forward(self, x):
        x_input = x.clone()
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x4 = self.cbam_block(x4)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        logits = self.outc(x) + x_input
        return logits


class ComplexUNet(nn.Module):
    """Complex U-Net without attention."""
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(ComplexUNet, self).__init__()
        self.inc = ComplexDoubleConv(n_channels, 32)
        self.down1 = ComplexDown(32, 64)
        self.down2 = ComplexDown(64, 128)
        self.down3 = ComplexDown(128, 256)

        self.up1 = ComplexUp(256, 128, bilinear)
        self.up2 = ComplexUp(128, 64, bilinear)
        self.up3 = ComplexUp(64, 32, bilinear)

        self.outc = ComplexOutConv(32, n_classes)

    def forward(self, x):
        x_input = x.clone()
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        logits = self.outc(x) + x_input
        return logits


class ComplexDoubleConv(nn.Module):
    """Two complex convolutions with complex ReLU activations."""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv_cpx = nn.Sequential(
            ComplexConv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),

            ComplexReLU(),
            ComplexConv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),

            ComplexReLU(),
        )

    def forward(self, x):
        return self.double_conv_cpx(x)


class ComplexBlurPool(nn.Module):
    def __init__(self, channels, stride=2):
        super().__init__()
        # Normalized binomial low-pass kernel.
        kernel = torch.tensor([
            [1, 4, 6, 4, 1],
            [4,16,24,16, 4],
            [6,24,36,24, 6],
            [4,16,24,16, 4],
            [1, 4, 6, 4, 1]
        ], dtype=torch.float32)
        kernel = kernel / kernel.sum()

        # Apply the same kernel independently to each channel.
        self.register_buffer(
            "weight",
            kernel[None, None, :, :].repeat(channels, 1, 1, 1)
        )
        self.stride = stride
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        xr = x.real
        xi = x.imag

        xr_blur = F.conv2d(
            xr, self.weight,
            stride=self.stride, padding=2,
            groups=self.channels
        )
        xi_blur = F.conv2d(
            xi, self.weight,
            stride=self.stride, padding=2,
            groups=self.channels
        )

        return torch.complex(xr_blur, xi_blur)


class ComplexDown(nn.Module):
    """Anti-aliased downscaling: complex blur + complex double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.blurpool = ComplexBlurPool(in_channels, stride=2)
        self.double_conv = ComplexDoubleConv(in_channels, out_channels)

    def forward(self, x):
        x = self.blurpool(x)
        x = self.double_conv(x)
        return x


class ComplexUp(nn.Module):
    """Upsample and fuse complex encoder features."""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()


        if bilinear:
            self.up = ComplexUpsample2(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = ComplexDoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = ComplexConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = ComplexDoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        # x1: from deeper layer, x2: skip connection
        x1 = self.up(x1)

        # Match spatial dimensions before concatenating the skip features.
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)

        # padding: [left, right, top, bottom]
        x1 = F.pad(
            x1,
            [diffX // 2, diffX - diffX // 2,
             diffY // 2, diffY - diffY // 2]
        )

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class ComplexOutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ComplexOutConv, self).__init__()
        self.conv = ComplexConv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class ComplexChannelAttention(nn.Module):
    def __init__(self, in_channels, ratio):
        super(ComplexChannelAttention, self).__init__()
        self.avg_pool = ComplexAdaptiveAvgPool2d((1, 1))
        self.max_pool = ComplexAdaptiveMaxPool2d((1, 1))

        # Share pointwise projections between the pooling branches.

        self.fc1   = ComplexConv2d(in_channels, in_channels // ratio, 1, bias=False)
        self.relu1 = ComplexReLU()

        self.fc2   = ComplexConv2d(in_channels // ratio, in_channels, 1, bias=False)
        self.sigmoid = ComplexSigmoid()

    def forward(self, x):

        x1 = self.avg_pool(x)
        x2 = self.fc1(x1)
        x3 = self.relu1(x2)
        avg_out = self.fc2(x3)

        x1_1 = self.max_pool(x)
        x2_2 = self.fc1(x1_1)
        x3_3 = self.relu1(x2_2)
        max_out = self.fc2(x3_3)

        out = avg_out + max_out

        return self.sigmoid(out)


class ComplexSpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(ComplexSpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = ComplexConv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = ComplexSigmoid()

    def forward(self, x):
        x_real = torch.real(x)
        x_imag = torch.imag(x)

        avg_out_real = torch.mean(x_real, dim=1, keepdim=True)
        avg_out_imag = torch.mean(x_imag, dim=1, keepdim=True)

        max_out_real, _ = torch.max(x_real, dim=1, keepdim=True)
        max_out_imag, _ = torch.max(x_imag, dim=1, keepdim=True)

        avg_out_c = torch.complex(avg_out_real - avg_out_imag, avg_out_real + avg_out_imag)  # [B, 1, H, W]
        max_out_c = torch.complex(max_out_real - max_out_imag, max_out_real + max_out_imag)  # [B, 1, H, W]

        # Concatenate average and maximum complex descriptors.
        x_cat = torch.cat([avg_out_c, max_out_c], dim=1) # Two complex descriptor channels.
        x_cat = x_cat.to(x.dtype)  # Preserve the input complex dtype.

        x_attn = self.conv1(x_cat)
        attn = self.sigmoid(x_attn)

        return x * attn

class ComplexCBAM(nn.Module):
    def __init__(self, in_channels, ratio=8, kernel_size=7):
        super(ComplexCBAM, self).__init__()
        self.channelattention = ComplexChannelAttention(in_channels, ratio=ratio)
        self.spatialattention = ComplexSpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        x = x * self.channelattention(x)
        x = self.spatialattention(x)
        return x


