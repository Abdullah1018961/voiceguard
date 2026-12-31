"""Load the trained CNN and classify one-second clips."""

import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import numpy as np

from audio_features import MfccExtractor, change_speed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "model")
RECHECK = {"play": 0.9}  # weak words that get a second look, and the confidence they then need


class VoiceModel:
    def __init__(self, folder=MODEL_DIR):
        path = os.path.join(folder, "voiceguard_model.keras")
        if not os.path.exists(path):
            sys.exit(
                "No model yet. Download voiceguard_model.zip from Colab into your Downloads folder, "
                "then run this again."
            )
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        c = self.cfg
        self.labels = c["labels"]
        self.sr, self.n_mfcc, self.n_fft, self.hop = c["sr"], c["n_mfcc"], c["n_fft"], c["hop"]
        self.mean = np.array(c["mean"], np.float32)[:, None]
        self.std = np.array(c["std"], np.float32)[:, None]
        self.mfcc = MfccExtractor(self.sr, self.n_mfcc, self.n_fft, self.hop)
        print("Loading model...", flush=True)
        import tensorflow as tf

        if tf.__version__ != c.get("tf_version"):
            print(f"  note: trained with TensorFlow {c.get('tf_version')}, this laptop has {tf.__version__}")
        self.net = tf.keras.models.load_model(path, compile=False)
        self.predict(np.zeros(self.sr, np.float32))  # first call is slow - do it now

    def predict_many(self, clips):
        x = np.stack([(self.mfcc(y) - self.mean) / self.std for y in clips])[..., None]
        return np.asarray(self.net(x, training=False))

    def predict(self, y):
        """(best word, confidence, second word, its confidence)"""
        p = self.predict_many([y])[0]
        a, b = np.argsort(p)[::-1][:2]
        return self.labels[a], float(p[a]), self.labels[b], float(p[b])

    def recheck(self, y, heard):
        """Second look for weak words (RECHECK): was it one of them, just said faster / slower than in training?
        Returns (word, confidence) or None. Only used when the first answer was unsure or _unknown_."""
        found = [(0.0, None)]
        for word, need in RECHECK.items():
            if word in self.labels and heard in (word, "_unknown_"):
                p = self.predict_many([change_speed(y, r) for r in (0.82, 0.9, 1.1, 1.2)])[
                    :, self.labels.index(word)
                ].max()
                if p >= need:
                    found.append((float(p), word))
        conf, word = max(found, key=lambda f: f[0])
        return (word, conf) if word else None
