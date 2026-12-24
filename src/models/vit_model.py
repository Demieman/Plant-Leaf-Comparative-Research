import torch
import torch.nn as nn

class PlantDiseaseViT(nn.Module):
    def __init__(
        self,
        num_classes=10,
        image_size=160,
        patch_size=16,
        embed_dim=192,
        num_heads=3,
        depth=4,
        mlp_dim=384,
        dropout=0.1
    ):
        super().__init__()

        if image_size % patch_size != 0:
            raise ValueError("Image size must be divisible by patch size.")

        num_patches = (image_size // patch_size) ** 2

        self.patch_embedding = nn.Conv2d(
            3,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        self.class_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )

        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth
        )

        self.norm = nn.LayerNorm(embed_dim)

        self.classifier = nn.Linear(
            embed_dim,
            num_classes
        )

        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x):
        x = self.patch_embedding(x)

        x = x.flatten(2)
        x = x.transpose(1, 2)

        batch_size = x.shape[0]

        class_token = self.class_token.expand(
            batch_size, -1, -1
        )

        x = torch.cat((class_token, x), dim=1)
        x = x + self.position_embedding

        x = self.dropout(x)
        x = self.transformer(x)

        x = self.norm(x[:, 0])

        return self.classifier(x)


if __name__ == "__main__":
    model = PlantDiseaseViT()

    sample = torch.randn(2, 3, 160, 160)
    output = model(sample)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )
    trainable_parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )
    print("Model: PlantDiseaseViT")
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Image patches:", 100)
    print("Total parameters:", f"{total_parameters:,}")
    print("Trainable parameters:", f"{trainable_parameters:,}")
