"""Is this the owner's voice? Compares a spoken word with a stored voiceprint.

The voice encoder is Resemblyzer's pretrained network (Apache 2.0, see model/THIRD_PARTY.md). I did not
train it. Its three LSTM layers are written out in NumPy here, so the app does not need PyTorch.
The voiceprint is made on the laptop from the owner's clips and is never uploaded (see .gitignore).

This check stops OTHER PEOPLE. It does not stop a recording of the owner: that is the owner's voice.
"""

import json
import os

import numpy as np
from scipy.special import expit as sigmoid

from audio_features import mel_filters

SR = 16000
N_FFT, HOP = 400, 160  # 25 ms windows, 10 ms steps
ENCODER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "speaker_encoder.npz")
VOICEPRINT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "voiceprint.json")
MIN_CLIPS = 10
REFUSE_OWN = 0.10  # the limit refuses about this share of the owner's words, chosen in evaluation/harder_tests.py


def speech_only(y, margin=0.05):
    """Cut the quiet parts before and after the word."""
    n = len(y) // HOP
    level = np.sqrt(np.mean(y[: n * HOP].reshape(n, HOP) ** 2, axis=1))
    loud = np.flatnonzero(level > max(0.1 * level.max(), 1e-6))
    if len(loud) == 0:
        return y
    start = max(0, loud[0] * HOP - int(margin * SR))
    return y[start : (loud[-1] + 1) * HOP + int(margin * SR)]


class SpeakerEncoder:
    """Turns speech into 256 numbers that are similar for the same person."""

    def __init__(self, path=ENCODER):
        with np.load(path) as f:
            self.w = {k: f[k].astype(np.float32) for k in f.files}
        self.window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
        self.mel = mel_filters(SR, N_FFT, 40)

    def mel_frames(self, y):
        y = np.asarray(y, np.float64)
        rms = np.sqrt(np.mean(y**2)) + 1e-9
        y = y * max(1.0, 10 ** (-30 / 20) / rms)  # make quiet clips as loud as -30 dBFS
        y = np.pad(y, N_FFT // 2)
        starts = HOP * np.arange((len(y) - N_FFT) // HOP + 1)
        frames = y[starts[:, None] + np.arange(N_FFT)] * self.window
        return ((np.abs(np.fft.rfft(frames, axis=1)) ** 2) @ self.mel.T).astype(np.float32)

    def lstm(self, x, layer):
        """One LSTM layer over all time steps, using PyTorch's gate order: input, forget, cell, output."""
        wx, wh = self.w[f"lstm_weight_ih_l{layer}"], self.w[f"lstm_weight_hh_l{layer}"]
        bias = self.w[f"lstm_bias_ih_l{layer}"] + self.w[f"lstm_bias_hh_l{layer}"]
        h = c = np.zeros(256, np.float32)
        out = np.empty((len(x), 256), np.float32)
        from_input = x @ wx.T + bias
        for t in range(len(x)):
            i, f, g, o = np.split(from_input[t] + wh @ h, 4)
            c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
            h = sigmoid(o) * np.tanh(c)
            out[t] = h
        return out

    def __call__(self, y):
        x = self.mel_frames(speech_only(y))
        for layer in range(3):
            x = self.lstm(x, layer)
        e = np.maximum(0, self.w["linear_weight"] @ x[-1] + self.w["linear_bias"])
        return e / (np.linalg.norm(e) + 1e-9)


def make_voiceprint(embeddings):
    """The average voice of several clips."""
    mean = np.mean(embeddings, axis=0)
    return mean / np.linalg.norm(mean)


class SpeakerCheck:
    def __init__(self, voiceprint, limit, encoder=None):
        self.voiceprint, self.limit = np.asarray(voiceprint, np.float32), limit
        self.encoder = encoder or SpeakerEncoder()

    def score(self, clip):
        """1 = same voice, lower = less similar."""
        return float(self.encoder(clip) @ self.voiceprint)

    def is_owner(self, clip):
        score = self.score(clip)
        return score >= self.limit, score

    def save(self, path=VOICEPRINT):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"limit": self.limit, "voiceprint": self.voiceprint.tolist()}, f)

    @classmethod
    def load(cls, path=VOICEPRINT):
        """The stored check, or None if nobody has enrolled."""
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["voiceprint"], d["limit"])


def own_limit(embeddings):
    """Compare each clip with the average of the others: how similar is this voice to itself?"""
    e = np.asarray(embeddings)
    scores = [make_voiceprint(np.delete(e, i, axis=0)) @ e[i] for i in range(len(e))]
    return float(np.quantile(scores, REFUSE_OWN))


def enroll(clips, encoder=None):
    if len(clips) < MIN_CLIPS:
        raise ValueError(f"need at least {MIN_CLIPS} clips, got {len(clips)}")
    encoder = encoder or SpeakerEncoder()
    embeddings = [encoder(c) for c in clips]
    return SpeakerCheck(make_voiceprint(embeddings), own_limit(embeddings), encoder)
