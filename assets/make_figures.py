"""Rebuild the README figures from the numbers printed by the training notebook.

python assets/make_figures.py                  results chart only
python assets/make_figures.py path/to/clip.wav also redraws pipeline.png from a one-second clip
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
TEAL, INDIGO, AMBER, RED, SLATE = "#0f766e", "#4f46e5", "#f59e0b", "#ef4444", "#64748b"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# notebooks/VoiceGuard_Training.ipynb, cell 7 (simulated new rooms)
THRESHOLD = [0.5, 0.6, 0.7, 0.8, 0.9]
COMMAND_DONE = [92.0, 89.6, 88.7, 86.9, 82.2]
FALSE_TRIGGER = [10.4, 7.2, 4.7, 1.8, 0.4]


def threshold_chart():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, values, colour, title in (
        (axes[0], COMMAND_DONE, TEAL, "My command is carried out (%)"),
        (axes[1], FALSE_TRIGGER, RED, "Noise or other talk triggers a command (%)"),
    ):
        ax.plot(THRESHOLD, values, color=colour, marker="o", lw=2.5)
        ax.axvline(0.8, color=SLATE, ls="--", lw=1)
        for x, v in zip(THRESHOLD, values, strict=True):
            ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(4, 8), color=colour)
        ax.set(title=title, xlabel="Minimum confidence", xticks=THRESHOLD, xlim=(0.47, 0.95))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylim(70, 100)
    axes[1].set_ylim(0, 13)
    axes[1].text(0.79, 11.8, "app default", color=SLATE, ha="right")
    fig.tight_layout()
    fig.savefig(HERE / "threshold.png", dpi=150)


def pipeline(path):
    import soundfile as sf

    from voice_model import VoiceModel

    clip, rate = sf.read(path, dtype="float32")
    model = VoiceModel()
    probability = model.predict_many([clip])[0]
    top = np.argsort(probability)[::-1][:5][::-1]

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.1, 1.2, 1]})
    axes[0].plot(np.arange(len(clip)) / rate, clip, color=TEAL, lw=0.7)
    axes[0].set(title="1. One second from the microphone", xlabel="Time (s)", ylabel="Amplitude")
    axes[1].imshow(
        (model.mfcc(clip) - model.mean) / model.std, origin="lower", aspect="auto", cmap="viridis", extent=(0, 1, 0, 40)
    )
    axes[1].set(title="2. Normalised 40 x 51 MFCC matrix", xlabel="Time (s)", ylabel="MFCC coefficient")
    axes[2].barh([model.labels[i] for i in top], probability[top] * 100, color=[SLATE] * 4 + [INDIGO])
    axes[2].set(title="3. CNN output, top 5 of 29 classes", xlabel="Confidence (%)", xlim=(0, 118))
    for y, i in enumerate(top):
        axes[2].text(probability[i] * 100 + 2, y, f"{probability[i] * 100:.1f}%", va="center")
    fig.tight_layout()
    fig.savefig(HERE / "pipeline.png", dpi=150)


if __name__ == "__main__":
    threshold_chart()
    if len(sys.argv) > 1:
        pipeline(sys.argv[1])
