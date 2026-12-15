import torch
import torch.nn as nn


class DSCResidualUnit(nn.Module):
    """
    LWAMCNet depthwise-separable convolution residual unit.

    Input/output:
        (B, C, T) -> (B, C, T)

    Each DSC consists of:
        depthwise 1D convolution
        pointwise 1x1 convolution

    Two DSC operations are used inside the residual unit.
    """

    def __init__(self, channels, kernel_size=5):
        super().__init__()

        pad = kernel_size // 2

        # DSC 1
        self.dw1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=pad,
            groups=channels,
            bias=True
        )

        self.pw1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=1,
            bias=True
        )

        self.bn1 = nn.BatchNorm1d(channels)

        # DSC 2
        self.dw2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=pad,
            groups=channels,
            bias=True
        )

        self.pw2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=1,
            bias=True
        )

        self.bn2 = nn.BatchNorm1d(channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x

        out = self.dw1(x)
        out = self.pw1(out)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.dw2(out)
        out = self.pw2(out)
        out = self.bn2(out)

        out = out + residual
        out = self.relu(out)

        return out


class DSCResidualStack(nn.Module):
    """
    One LWAMCNet DSC residual stack.

    Input:
        (B, C_in, T)

    Output:
        (B, 32, T/2)
    """

    def __init__(self, in_channels, out_channels=32, kernel_size=5):
        super().__init__()

        # Linear 1x1 convolution used to set the feature dimension.
        self.fuse = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=True
        )

        self.unit1 = DSCResidualUnit(
            out_channels,
            kernel_size
        )

        self.unit2 = DSCResidualUnit(
            out_channels,
            kernel_size
        )

        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.fuse(x)
        x = self.unit1(x)
        x = self.unit2(x)
        x = self.pool(x)

        return x


class GDWConv(nn.Module):
    """
    Global depthwise convolution.

    For RadioML2016.10A after three stacks:

        (B, 32, 16)

    becomes:

        (B, 32, 1)

    and is flattened to:

        (B, 32)
    """

    def __init__(self, channels, time_length):
        super().__init__()

        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=time_length,
            groups=channels,
            bias=True
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x.squeeze(-1)


class LWAMCNet(nn.Module):
    """
    LWAMCNet reconstructed for RadioML2016.10A.

    Input:
        (B, 2, 128)

    Architecture:

        2 x 128
           |
           v
        First Conv: 2 -> 64, k=5
           |
           v
        DSC Residual Stack 1
        64 -> 32, /2
           |
           v
        DSC Residual Stack 2
        32 -> 32, /2
           |
           v
        DSC Residual Stack 3
        32 -> 32, /2
           |
           v
        GDWConv
        32 x 16 -> 32
           |
           v
        FC
        32 -> 11
    """

    def __init__(
        self,
        num_classes=11,
        input_length=128,
        first_channels=64,
        channels=32,
        kernel_size=5
    ):
        super().__init__()

        self.input_length = input_length

        # Paper: First Conv, 2x5 ReLU.
        self.first_conv = nn.Conv1d(
            in_channels=2,
            out_channels=first_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=True
        )

        self.first_relu = nn.ReLU(inplace=True)

        # RadioML2016.10A uses L=3.
        self.stack1 = DSCResidualStack(
            first_channels,
            channels,
            kernel_size
        )

        self.stack2 = DSCResidualStack(
            channels,
            channels,
            kernel_size
        )

        self.stack3 = DSCResidualStack(
            channels,
            channels,
            kernel_size
        )

        # 128 -> 64 -> 32 -> 16
        final_length = input_length // 8

        self.gdwconv = GDWConv(
            channels,
            final_length
        )

        self.fc = nn.Linear(
            channels,
            num_classes
        )

    def forward(self, x):

        # (B, 2, 128)
        x = self.first_conv(x)

        # (B, 64, 128)
        x = self.first_relu(x)

        # (B, 32, 64)
        x = self.stack1(x)

        # (B, 32, 32)
        x = self.stack2(x)

        # (B, 32, 16)
        x = self.stack3(x)

        # (B, 32)
        x = self.gdwconv(x)

        # (B, 11)
        x = self.fc(x)

        return x