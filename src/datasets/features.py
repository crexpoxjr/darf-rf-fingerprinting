"""Network input features built from a raw I/Q window (shape (2, T) or (B, 2, T)).

One definition, in NumPy (data loaders) and PyTorch (robustness suite and differentiable attacks):

* ``channels=2``: the I/Q pair, standardized jointly over both channels and all samples. A shared scale keeps the
  relative gain of I and Q, which carries the transmitter's I/Q imbalance.
* ``channels=4``: the standardized I/Q pair, plus the magnitude in units of the window's RMS amplitude and the phase
  divided by pi. Every channel is then independent of the received power and of comparable size.

The 4-channel layout used to be standardized *jointly* with the phase in radians. Phase spans +-pi whatever the
signal level, so for weak recordings (ORACLE windows have a raw amplitude near 0.003) the joint scale was set by the
phase alone and the I, Q, and magnitude channels shrank to almost zero.
"""
from __future__ import annotations

import math

import numpy as np
import torch

EPS = 1e-8


def make_features_np(window: np.ndarray, channels: int = 2, normalize: bool = True) -> np.ndarray:
    iq = np.asarray(window, dtype=np.float32)[:2]
    if channels not in (2, 4):
        raise ValueError(f"Supported channel counts are 2 or 4, got {channels}")
    i, q = iq[0], iq[1]
    out = (iq - iq.mean()) / (iq.std() + EPS) if normalize else iq
    if channels == 2:
        return out.astype(np.float32)
    magnitude = np.sqrt(i * i + q * q)
    phase = np.arctan2(q, i)
    if normalize:
        magnitude = magnitude / (np.sqrt(np.mean(magnitude * magnitude)) + EPS)
        phase = phase / math.pi
    return np.concatenate([out, magnitude[None], phase[None]], axis=0).astype(np.float32)


def make_features_torch(raw_x: torch.Tensor, channels: int = 2, normalize: bool = True) -> torch.Tensor:
    if raw_x.ndim == 2:
        raw_x = raw_x.unsqueeze(0)
    if raw_x.ndim != 3 or raw_x.shape[1] != 2:
        raise ValueError(f"Expected raw input shape (B, 2, T), got {tuple(raw_x.shape)}")
    if int(channels) not in (2, 4):
        raise ValueError(f"Supported channel counts are 2 or 4, got {channels}")
    iq = raw_x
    if normalize:
        mean = iq.mean(dim=(1, 2), keepdim=True)
        std = iq.std(dim=(1, 2), keepdim=True, unbiased=False)
        out = (iq - mean) / (std + EPS)
    else:
        out = iq
    if int(channels) == 2:
        return out
    i, q = raw_x[:, 0, :], raw_x[:, 1, :]
    magnitude = torch.sqrt(torch.clamp(i.square() + q.square(), min=1e-12))
    phase = torch.atan2(q, i)
    if normalize:
        magnitude = magnitude / (magnitude.square().mean(dim=1, keepdim=True).sqrt() + EPS)
        phase = phase / math.pi
    return torch.cat([out, magnitude.unsqueeze(1), phase.unsqueeze(1)], dim=1)
