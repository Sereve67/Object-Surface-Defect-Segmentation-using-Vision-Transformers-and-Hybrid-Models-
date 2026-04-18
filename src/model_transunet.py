import torch
import torch.nn as nn

from src.model_unet import ConvBlock, DecoderBlock


class TransformerBottleneck(nn.Module):
    def __init__(self, image_size=224, hidden_dim=512, depth=4, num_heads=8, dropout=0.1):
        super().__init__()
        bottleneck_tokens = (image_size // 16) ** 2
        self.position_embedding = nn.Parameter(torch.zeros(1, bottleneck_tokens, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = tokens + self.position_embedding[:, : tokens.shape[1]]
        tokens = self.encoder(tokens)
        tokens = self.norm(tokens)
        return tokens.transpose(1, 2).reshape(batch_size, channels, height, width)


class DefectTransUNet(nn.Module):
    def __init__(self, image_size=224, in_channels=3, out_channels=1, base_channels=32):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.enc4 = ConvBlock(base_channels * 4, base_channels * 8)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = ConvBlock(base_channels * 8, base_channels * 16)
        self.transformer = TransformerBottleneck(image_size=image_size, hidden_dim=base_channels * 16)

        self.dec4 = DecoderBlock(base_channels * 16, base_channels * 8, base_channels * 8)
        self.dec3 = DecoderBlock(base_channels * 8, base_channels * 4, base_channels * 4)
        self.dec2 = DecoderBlock(base_channels * 4, base_channels * 2, base_channels * 2)
        self.dec1 = DecoderBlock(base_channels * 2, base_channels, base_channels)
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        skip1 = self.enc1(x)
        skip2 = self.enc2(self.pool(skip1))
        skip3 = self.enc3(self.pool(skip2))
        skip4 = self.enc4(self.pool(skip3))

        bottleneck = self.bottleneck(self.pool(skip4))
        bottleneck = self.transformer(bottleneck)

        x = self.dec4(bottleneck, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)
        return self.head(x)
