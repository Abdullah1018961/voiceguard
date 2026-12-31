"""Turn one second of audio into the 40 x 51 MFCC matrix the CNN was trained on.

Written with NumPy and SciPy only, so the live app does not need librosa. The tests check it
against librosa.feature.mfcc, which the training notebook used.
"""

import numpy as np
from scipy.fft import dct


def mel_filters(sr, n_fft, n):
    """Triangular mel filter bank (Slaney scale, area normalised), shape (n, n_fft // 2 + 1)."""

    def to_hz(m):
        return np.where(m < 15, m * 200 / 3, 1000 * np.exp(np.log(6.4) / 27 * (m - 15)))

    top = 15 + np.log(sr / 2 / 1000) * 27 / np.log(6.4)
    p = to_hz(np.linspace(0, top, n + 2))
    f = np.fft.rfftfreq(n_fft, 1 / sr)[None]
    lo, mid, hi = p[:-2, None], p[1:-1, None], p[2:, None]
    return np.maximum(0, np.minimum((f - lo) / (mid - lo), (hi - f) / (hi - mid))) * 2 / (hi - lo)


class MfccExtractor:
    """Same result as librosa.feature.mfcc in the notebook, without needing librosa."""

    def __init__(self, sr=16000, n_mfcc=40, n_fft=512, hop=320, n_mels=128):
        self.sr, self.n_mfcc, self.n_fft, self.hop = sr, n_mfcc, n_fft, hop
        self.window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
        self.mel = mel_filters(sr, n_fft, n_mels)

    def __call__(self, y):
        y = np.pad(np.asarray(y, np.float64), self.n_fft // 2)
        starts = self.hop * np.arange((len(y) - self.n_fft) // self.hop + 1)
        frames = y[starts[:, None] + np.arange(self.n_fft)[None]] * self.window
        power = self.mel @ (np.abs(np.fft.rfft(frames, axis=1)) ** 2).T
        db = 10 * np.log10(np.maximum(1e-10, power))
        db = np.maximum(db, db.max() - 80)
        return dct(db, axis=0, type=2, norm="ortho")[: self.n_mfcc].astype(np.float32)


def change_speed(y, r):
    """r > 1 = faster, r < 1 = slower; always returns the same length, word stays in the middle"""
    n = len(y)
    z = np.interp(np.arange(0, n, r), np.arange(n), y).astype(np.float32)
    if len(z) >= n:
        s = (len(z) - n) // 2
        return z[s : s + n]
    a = (n - len(z)) // 2
    return np.pad(z, (a, n - len(z) - a))
