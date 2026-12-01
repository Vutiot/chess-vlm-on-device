"""Baseline: a small CNN that classifies each of the 64 squares (needs torch).

The board must fill the image, with straight edges and white at the bottom: each square is an equal crop.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import nn

from .data import FenSFTDataset, resize_board
from .fen import board_to_grid, grid_to_board

CLASSES = ".PNBRQKpnbrqk"
SQUARE = 32  # pixels per square: the board is resized to 256 x 256


def to_squares(img: Image.Image) -> torch.Tensor:
    """Board image -> (64, 3, 32, 32) in [-1, 1], in FEN order (a8 to h8, ..., a1 to h1)."""
    pixels = torch.from_numpy(np.array(resize_board(img.convert("RGB"), 8 * SQUARE)))
    squares = pixels.reshape(8, SQUARE, 8, SQUARE, 3).permute(0, 2, 4, 1, 3).reshape(64, 3, SQUARE, SQUARE)
    return squares.float() / 127.5 - 1


def to_labels(board: str) -> torch.Tensor:
    return torch.tensor([CLASSES.index(p) for row in board_to_grid(board) for p in row])


def to_board(classes: torch.Tensor) -> str:
    pieces = [CLASSES[i] for i in classes.tolist()]
    return grid_to_board([pieces[8 * r:8 * r + 8] for r in range(8)])


class SquareDataset(FenSFTDataset):
    """Same images and augmentation as the VLMs, but without the border, which would shift the squares."""

    def __init__(self, rows: list[dict], augment_p: float = 0.0, seed: int = 0):
        super().__init__(rows, augment_p, None, seed, border=False)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return to_squares(self.load_image(i)), to_labels(self.rows[i]["fen"])


class SquareCNN(nn.Module):
    """About 290k weights (1.2 MB) with width=32. Input (n, 3, 32, 32), output (n, 13)."""

    def __init__(self, width: int = 32):
        super().__init__()
        layers, channels = [], 3
        for out in (width, 2 * width, 4 * width):
            for c in (channels, out):
                layers += [nn.Conv2d(c, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU()]
            layers.append(nn.MaxPool2d(2))
            channels = out
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(channels, len(CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


@torch.inference_mode()
def predict_board(model: SquareCNN, img: Image.Image) -> str:
    """The model must be in eval mode."""
    device = next(model.parameters()).device
    return to_board(model(to_squares(img).to(device)).argmax(1).cpu())
