"""Harder tests than the notebook: new speakers, running speech, new noise, strangers and replayed audio.

    python evaluation/harder_tests.py --data <folder> [--owner <folder with the owner's clips>]

<folder> must hold clones of three public collections, none of which was used in training:
    AudioMNIST   https://github.com/soerenab/AudioMNIST      60 speakers saying digits
    MS-SNSD      https://github.com/microsoft/MS-SNSD        running speech (clean_test) and noise (noise_test)
    ESC-50       https://github.com/karolpiczak/ESC-50       2,000 everyday sounds
Results are written to evaluation/results.json.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import record_custom as rc
from run_voiceguard import DIGITS, decide
from speaker_check import SpeakerEncoder, enroll, make_voiceprint, own_limit
from voice_model import VoiceModel
from windows_actions import ACTIONS

SR, MIN_CONF = 16000, 0.8
ENROLL = 20  # clips used for each AudioMNIST voiceprint


def read(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    return y if sr == SR else resample_poly(y, SR, sr).astype(np.float32)


def one_second(y):
    """Same framing as the live app: half a second of quiet around the word, then the word centred."""
    y = y / max(1e-6, np.abs(y).max()) * 0.5
    return rc.loudest_second(np.pad(y, SR // 2)).astype(np.float32)


# ------------------------------------------------------------------ 1) new speakers
def load_speakers(folder, per_digit=5):
    """{speaker: [(digit word, clip), ...]}, evenly spread over the 50 takes of each digit."""
    out = {}
    for d in sorted(glob.glob(os.path.join(folder, "AudioMNIST", "data", "[0-9][0-9]"))):
        s = os.path.basename(d)
        out[s] = [
            (DIGITS[n - 1], one_second(read(os.path.join(d, f"{n}_{s}_{take}.wav"))))
            for take in range(0, 50, 50 // per_digit)
            for n in range(1, 10)
        ]
    return out


def test_speakers(model, speakers):
    rows = {}
    for s, clips in speakers.items():
        p = model.predict_many([c for _, c in clips])
        got, conf = [model.labels[i] for i in p.argmax(1)], p.max(1)
        right = np.array([g == w for g, (w, _) in zip(got, clips, strict=True)])
        command = np.array([not g.startswith("_") for g in got]) & (conf >= MIN_CONF)
        rows[s] = [right.mean(), (right & command).mean(), (~right & command).mean()]
    t = np.array(list(rows.values()))
    return {
        "speakers": len(t),
        "clips": sum(map(len, speakers.values())),
        "accuracy": t[:, 0].mean(),
        "worst_speaker": t[:, 0].min(),
        "median_speaker": float(np.median(t[:, 0])),
        "best_speaker": t[:, 0].max(),
        "accepted_right": t[:, 1].mean(),
        "accepted_wrong": t[:, 2].mean(),
    }


# ------------------------------------------------------------------ 2) false triggers per hour
class EndOfAudio(Exception):
    pass


class RecordedMic:
    """Feeds recordings to the app's own capture() in 10 ms blocks, one file after the other."""

    def __init__(self, files, gap=0.6):
        self.files, self.gap, self.seconds = iter(files), int(gap * SR), 0.0
        self.y, self.i, self.rng = np.zeros(0, np.float32), 0, np.random.default_rng(42)

    def block(self, timeout=0.3):
        if self.i + rc.FRAME > len(self.y):
            path = next(self.files, None)
            if path is None:
                raise EndOfAudio
            y = read(path)
            quiet = self.rng.normal(0, 0.0005, self.gap).astype(np.float32)
            self.y, self.i = np.concatenate([quiet, y / max(1e-6, np.abs(y).max()) * 0.5]), 0
        self.i += rc.FRAME
        self.seconds += rc.FRAME / SR
        return self.y[self.i - rc.FRAME : self.i]


def clips_cut_out(files):
    """Run the live word detector like listen() does, also measuring the room again after 4 bad sounds."""

    def room():
        return rc.room_level(np.concatenate([mic.block() for _ in range(100)]))

    quiet_room = 0.0005
    mic, clips, noise, bad = RecordedMic(files), [], quiet_room, 0
    try:
        while True:
            status, clip = rc.capture(mic, noise)
            if status == "ok":
                clips.append(clip)
                bad = 0
            elif status == "bad":
                bad += 1
                if bad >= 4:
                    noise, bad = room(), 0
            elif status == "timeout" and noise > 1.5 * quiet_room:
                noise = room()
    except EndOfAudio:
        return clips, mic.seconds / 3600


# ------------------------------------------------------------------ 3) speaker check
def pairs(vectors, enrolled, ids):
    """Scores of the same person and of other people, each against the enrolled voices in ids."""
    same = np.concatenate([vectors[s][ENROLL:] @ enrolled[s] for s in ids])
    other = np.concatenate([vectors[t][ENROLL:] @ enrolled[s] for s in ids for t in ids if t != s])
    return same, other


def replay(y, rng, low, drive, echo):
    """Simulated loudspeaker in a room: weak bass below `low` Hz, distortion, echo and a little noise."""
    y = sosfilt(butter(2, [low, 7000], "bandpass", fs=SR, output="sos"), y)
    y = np.tanh(drive * y / (np.abs(y).max() + 1e-9))
    n = int(0.3 * SR)
    room = rng.normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n) * echo
    room[0] = 1
    y = fftconvolve(y, room)[: len(y)]
    y = y / np.abs(y).max() * 0.35
    return (y + rng.normal(0, 0.003, len(y))).astype(np.float32)


def test_speaker_check(vectors, ids):
    """Each speaker in ids enrols with 20 clips; then their other clips and everybody else's are checked."""
    refused, let_in = [], []
    for s in ids:
        voice, limit = make_voiceprint(vectors[s][:ENROLL]), own_limit(vectors[s][:ENROLL])
        refused.append((vectors[s][ENROLL:] @ voice < limit).mean())
        let_in += [(vectors[t] @ voice >= limit).mean() for t in ids if t != s]
    return {"speakers": len(ids), "owner_refused": np.mean(refused), "stranger_accepted": np.mean(let_in)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--owner", help="folder with one sub-folder of clips per word")
    args = a.parse_args()
    model, encoder, out = VoiceModel(), SpeakerEncoder(), {}

    speakers = load_speakers(args.data)
    out["new_speakers"] = test_speakers(model, speakers)
    vectors = {s: np.array([encoder(c) for _, c in clips]) for s, clips in speakers.items()}
    ids = sorted(vectors)
    out["speaker_check_choose"] = test_speaker_check(vectors, ids[::2])  # REFUSE_OWN was chosen on these 30
    out["speaker_check"] = test_speaker_check(vectors, ids[1::2])  # and is reported on the other 30

    owner = None
    if args.owner:
        rng, train, held = np.random.default_rng(42), [], []
        for w in rc.CUSTOM_WORDS:
            files = sorted(glob.glob(os.path.join(args.owner, w, "*.wav")))
            pick = set(files[:: max(1, len(files) // 10)][:10])  # the same 10 as enroll_owner()
            train += [read(f) for f in files if f in pick]
            held += [(w, read(f)) for f in files if f not in pick]
        owner = enroll(train, encoder)

        def rate(clips, any_word=False):
            before = [d[2] and (any_word or d[0] == w) for w, d in ((w, decide(model, c, MIN_CONF)) for w, c in clips)]
            after = [ok and owner.is_owner(c)[0] for ok, (_, c) in zip(before, clips, strict=True)]
            return {"clips": len(clips), "before": np.mean(before), "after": np.mean(after)}

        good = [(w, replay(c, rng, 100, 0.3, 0.01)) for w, c in held]
        phone = [(w, replay(c, rng, 450, 2.5, 0.03)) for w, c in held]
        out["owner"] = {
            "limit": owner.limit,
            "live": rate(held),
            "replayed_good_loudspeaker": rate(good),
            "replayed_phone_loudspeaker": rate(phone),
            "strangers_any_word": rate([wc for s in ids[1::2] for wc in speakers[s]], any_word=True),
        }

    for name, folder in (
        ("running_speech", "MS-SNSD/clean_test"),
        ("noise", "MS-SNSD/noise_test"),
        ("everyday_sounds", "ESC-50/audio"),
    ):
        clips, hours = clips_cut_out(sorted(glob.glob(os.path.join(args.data, folder, "*.wav"))))
        heard = [(decide(model, c, MIN_CONF), c) for c in clips]
        commands = [(d[0], c) for d, c in heard if d[2] and d[0] in ACTIONS]
        words = [w for w, _ in commands]
        out[name] = {
            "hours": hours,
            "clips_cut_out": len(clips),
            "false_commands": len(words),
            "per_hour": len(words) / hours,
            "by_word": {w: words.count(w) for w in sorted(set(words), key=words.count, reverse=True)},
        }
        if owner:
            passed = [w for w, c in commands if owner.is_owner(c)[0]]
            out[name]["per_hour_with_speaker_check"] = len(passed) / hours

    text = json.dumps(out, indent=2, default=lambda v: round(float(v), 4))
    print(text)
    with open(os.path.join(ROOT, "evaluation", "results.json"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
