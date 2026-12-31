"""
VoiceGuard - recorder for custom.zip (used by cell 3 of VoiceGuard_Training.ipynb)

Makes this layout, exactly what the notebook expects:
    custom/
      chrome/ delete/ lock/ screenshot/ search/
      play/ stop/ forward/ backward/           (50 clips each)
      _silence_/                               (optional, 1 s clips of your room noise)
      _unknown_/                               (optional, ~100 x 1 s of other words)
      on/ off/ up/ ...                         (optional, 30 each, your voice)
Every clip: 16 kHz, mono, 16-bit WAV, exactly 1 second, word in the middle.

HOW RECORDING WORKS (no beeps, no timer):
    The mic listens all the time. Say the word, pause about 1 second, say it again...
    A clip is saved ONLY when a real word was heard. Noise / clicks / half words are rejected.

Run:    python src/record_custom.py
        python src/record_custom.py --clean     (check existing clips, move empty ones to rejected/)
Keys while recording a word:  r = delete last clip   l = listen to last clip   p = pause   q = back to menu
You can stop any time - it continues where you left off next time.
"""

import collections
import os
import queue
import random
import shutil
import sys
import time
import zipfile

import numpy as np
import sounddevice as sd
import soundfile as sf

try:
    import msvcrt  # Windows: read single key presses
except ImportError:
    msvcrt = None

SR = 16000
FRAME = 160  # 10 ms
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "custom")
ZIP = os.path.join(ROOT, "custom.zip")
REJECTED = os.path.join(ROOT, "rejected")  # outside custom/ so it never goes into the zip

CLIPS_PER_WORD = 50  # raise this (e.g. 80) for better accuracy on your words
CUSTOM_WORDS = ["chrome", "delete", "lock", "screenshot", "search", "play", "stop", "forward", "backward"]
REQUIRED = {w: CLIPS_PER_WORD for w in CUSTOM_WORDS}
OPTIONAL = {w: 30 for w in ["on", "off", "up", "down", "left", "right", "go", "yes", "no"]}
SILENCE_N, UNKNOWN_N = 175, 100
SILENCE_PER_PLACE = 45  # seconds of room noise per place
BACKUP_DIR = os.path.join(os.path.expanduser("~"), "Documents", "VoiceGuard_backup")

# word detection
PREROLL = 0.5  # s of audio kept from before the word starts
END_SILENCE = 0.35  # s of quiet that means "word finished"
MAX_WORD = 1.0  # s - longer than this = not a single word
WAIT_HINT = 8  # s with nothing heard -> print a hint
MIN_PEAK = 0.06  # quality: loudest sample must reach this
MIN_SPEECH_MS = 150  # quality: at least this much actual voice in the clip

# words for _unknown_ - NOT any command word
OTHER_WORDS = """apple table window music water pencil garden yellow doctor rocket paper button
coffee orange monday camera banana silver kitchen pillow mango tiger planet guitar ticket
river hello purple thunder candle market jacket bottle summer winter laptop chicken
basket dinner pocket shadow forest island magnet butter ladder rabbit spider wallet cable
mirror carpet engine finger hammer lemon marble needle oven parrot puzzle rainbow saddle
tomato velvet whistle zebra anchor biscuit cactus dragon eagle feather glasses honey igloo
jungle kettle lantern monkey nephew ocean pepper quarter rubber salad turtle umbrella valley
waffle yogurt blanket cherry desert falcon ginger hockey insect jelly koala lobster muffin
noodle olive peanut quiet raisin sugar tunnel uncle violin walnut""".split()


# ---------------------------------------------------------------- helpers
def key():
    if msvcrt and msvcrt.kbhit():
        return msvcrt.getwch().lower()
    return None


def clear_keys():
    while msvcrt and msvcrt.kbhit():
        msvcrt.getwch()


def frame_rms(y):
    n = len(y) // FRAME
    return np.sqrt(np.mean(y[: n * FRAME].reshape(n, FRAME) ** 2, axis=1) + 1e-12)


def clip_quality(y, noise=None):
    """(ok, message). noise = room-noise RMS; if None it is estimated from the clip itself."""
    e = frame_rms(y)
    if noise is None:
        noise = float(np.percentile(e, 10))
    thr = max(noise * 3.5, 0.012)
    speech_ms = int((e > thr).sum()) * 10
    peak = float(np.abs(y).max())
    if peak < MIN_PEAK or speech_ms < MIN_SPEECH_MS:
        return False, f"no clear word (peak {peak:.2f}, voice {speech_ms} ms)"
    return True, "ok"


def loudest_second(y):
    """1-second clip with the spoken word in the MIDDLE (like the Google Speech Commands clips)."""
    if len(y) <= SR:
        return np.pad(y, (0, SR - len(y)))
    e = y.astype(np.float64) ** 2
    c = np.concatenate([[0.0], np.cumsum(e)])
    i = int(np.argmax(c[SR:] - c[:-SR]))  # loudest 1-second stretch
    seg = e[i : i + SR]
    w = seg - np.median(seg)  # ignore steady background noise
    w[w < 0] = 0
    centre = i + (int(np.sum(np.arange(SR) * w) / w.sum()) if w.sum() > 0 else SR // 2)
    start = int(np.clip(centre - SR // 2, 0, len(y) - SR))  # put the word's centre in the middle
    return y[start : start + SR]


def files_in(word):
    d = os.path.join(OUT, word)
    return sorted(f for f in os.listdir(d) if f.endswith(".wav")) if os.path.isdir(d) else []


def next_index(word):
    nums = [int(f.rsplit("_", 1)[1][:-4]) for f in files_in(word) if f.rsplit("_", 1)[-1][:-4].isdigit()]
    return max(nums) + 1 if nums else 0


def save(word, y):
    d = os.path.join(OUT, word)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{word.strip('_')}_{next_index(word):03d}.wav")
    sf.write(path, y.astype(np.float32), SR, subtype="PCM_16")
    return path


def clean_word(word):
    """Move clips without a clear word to rejected/<word>/. Returns how many were moved."""
    moved = 0
    for f in files_in(word):
        src = os.path.join(OUT, word, f)
        y, _ = sf.read(src, dtype="float32")
        ok, _ = clip_quality(y)
        if not ok:
            d = os.path.join(REJECTED, word)
            os.makedirs(d, exist_ok=True)
            dst = os.path.join(d, f)
            if os.path.exists(dst):
                dst = os.path.join(d, f"{f[:-4]}_{int(time.time() * 1000)}.wav")
            shutil.move(src, dst)
            moved += 1
    return moved


def clean_all():
    if not os.path.isdir(OUT):
        print("  nothing recorded yet")
        return
    total = 0
    for word in sorted(os.listdir(OUT)):
        if word == "_silence_" or not os.path.isdir(os.path.join(OUT, word)):
            continue  # silence is SUPPOSED to be quiet
        n = clean_word(word)
        total += n
        print(f"  {word:12s} kept {len(files_in(word)):3d}   moved {n:3d} empty -> rejected/{word}/")
    print(f"  done - {total} empty clips moved (not deleted). Record again to fill the gaps.")


# ---------------------------------------------------------------- microphone
class Mic:
    """Microphone that records continuously in the background in 10 ms blocks."""

    def __init__(self):
        self.q = queue.Queue()
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=FRAME, callback=self._cb)

    def _cb(self, indata, frames, t, status):
        self.q.put(indata[:, 0].copy())

    def __enter__(self):
        self.stream.start()
        return self

    def __exit__(self, *a):
        self.stream.stop()
        self.stream.close()

    def flush(self):
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                return

    def block(self, timeout=0.3):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def read(self, seconds):
        need, out, got = int(seconds * SR), [], 0
        while got < need:
            b = self.block(1.0)
            if b is not None:
                out.append(b)
                got += len(b)
        return np.concatenate(out)[:need]


def room_level(y):
    """Room noise RMS. The quieter part of the second counts, so somebody talking does not raise it much."""
    return float(np.percentile(frame_rms(y), 20))


def calibrate(mic):
    print("  measuring room noise - stay quiet for 1 second...", end=" ", flush=True)
    mic.flush()
    time.sleep(0.2)
    mic.flush()
    noise = room_level(mic.read(1.0))
    print(f"ok (noise level {noise:.4f})")
    if noise > 0.03:
        print("  ! the room is quite loud - turn off music/TV or move closer to the mic")
    return noise


def wait_quiet(mic, thr_off, seconds=0.3):
    quiet = 0
    while quiet * FRAME < seconds * SR:
        b = mic.block()
        if b is None:
            continue
        quiet = quiet + 1 if np.sqrt(np.mean(b**2)) < thr_off else 0


def capture(mic, noise):
    """Wait until a word is spoken. Returns (status, value):
    ("ok", clip) | ("bad", reason) | ("timeout", None) | ("key", k)"""
    thr_on, thr_off = max(noise * 4, 0.015), max(noise * 2.5, 0.010)
    pre = collections.deque(maxlen=int(PREROLL * SR / FRAME))
    buf, loud_run, quiet_run, waited = None, 0, 0, 0
    max_frames = int((PREROLL + MAX_WORD + END_SILENCE + 0.2) * SR / FRAME)
    while True:
        k = key()
        if k in ("r", "l", "p", "q"):
            return "key", k
        b = mic.block()
        if b is None:
            continue
        r = float(np.sqrt(np.mean(b**2)))
        if buf is None:  # waiting for the word to start
            waited += 1
            pre.append(b)
            loud_run = loud_run + 1 if r > thr_on else 0
            if loud_run >= 3:  # 30 ms of voice -> word started
                buf = list(pre)
            elif waited * FRAME > WAIT_HINT * SR:
                return "timeout", None
            continue
        buf.append(b)  # inside the word
        quiet_run = 0 if r > thr_off else quiet_run + 1
        if quiet_run * FRAME >= END_SILENCE * SR:
            break  # word finished
        if len(buf) > max_frames:
            wait_quiet(mic, thr_off)
            return "bad", "too long - say ONLY the word, then pause"
    while quiet_run * FRAME < 0.5 * SR:  # a bit more silence so 1 s always fits
        b = mic.block()
        if b is not None:
            buf.append(b)
            quiet_run += 1
    clip = loudest_second(np.concatenate(buf))
    ok, msg = clip_quality(clip, noise)
    return ("ok", clip) if ok else ("bad", msg)


def tick(mic):
    t = np.arange(int(SR * 0.05)) / SR
    sd.play((0.12 * np.sin(2 * np.pi * 1200 * t)).astype(np.float32), SR)
    sd.wait()
    time.sleep(0.1)
    mic.flush()  # don't record our own tick


# ---------------------------------------------------------------- recording modes
def record_word(mic, word, target, prompts=None):
    moved = clean_word(word)
    if moved:
        print(f"  {word}: moved {moved} empty old clips to rejected/{word}/ - they will be re-recorded")
    have = len(files_in(word))
    if have >= target:
        print(f"  {word}: already {have}/{target} - skipping")
        return True
    print(f"\n=== {word.upper()} : {have}/{target} done ===")
    if prompts:
        print("  Say the word shown, pause ~1 s, then the next one appears.")
    else:
        print(f"  Say '{word}' in your normal voice, pause ~1 s, say it again, pause... at your own pace.")
        print("  No beeps to wait for - a tick means a clip was saved.")
    print("  r = delete last   l = listen to last   p = pause   q = menu")
    input("  Press Enter to start...")
    noise = calibrate(mic)
    clear_keys()
    mic.flush()
    last = None
    while len(files_in(word)) < target:
        n = len(files_in(word))
        shown = prompts[n % len(prompts)] if prompts else word
        print(f"  [{n + 1:3d}/{target}]  say:  {shown.upper():<12s}", end="  ", flush=True)
        status, val = capture(mic, noise)
        if status == "ok":
            last = save(word, val)
            print(f"saved  (peak {np.abs(val).max():.2f})")
            tick(mic)
        elif status == "bad":
            print(f"x {val} - again")
        elif status == "timeout":
            print("... didn't hear you - speak louder / closer to the mic")
        elif val == "r":
            if last and os.path.exists(last):
                os.remove(last)
                last = None
                print("deleted last clip - redo")
            else:
                print("nothing to delete")
        elif val == "l":
            if last and os.path.exists(last):
                print("playing last clip...")
                y, _ = sf.read(last, dtype="float32")
                sd.play(y, SR)
                sd.wait()
            else:
                print("no clip yet")
            mic.flush()
        elif val == "p":
            input("paused - press Enter to continue...")
            clear_keys()
            mic.flush()
        elif val == "q":
            print("back to menu (progress saved)")
            return False
    print(f"  {word}: done ({len(files_in(word))} clips)")
    return True


def record_silence(mic):
    print(f"\n=== ROOM NOISE (_silence_) : {len(files_in('_silence_'))}/{SILENCE_N} done ===")
    print("  OPTIONAL - the notebook already simulates many rooms. DON'T talk near the mic.")
    ans = input(f"  Seconds to record in THIS place [Enter = {SILENCE_PER_PLACE}, q = menu]: ").strip().lower()
    if ans == "q":
        return
    need = int(ans) if ans.isdigit() and int(ans) > 0 else SILENCE_PER_PLACE
    time.sleep(0.5)  # skip the sound of the Enter key
    clear_keys()
    mic.flush()
    for k in range(need):
        print(f"\r  {need - k:3d}s left - don't talk   (q = stop early)   ", end="", flush=True)
        save("_silence_", mic.read(1.0))
        if key() == "q":
            break
    print(f"\n  _silence_: {len(files_in('_silence_'))}/{SILENCE_N}")


def build_zip():
    if not os.path.isdir(OUT):
        print("  nothing recorded yet")
        return
    n = 0
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for word in sorted(os.listdir(OUT)):
            for f in files_in(word):
                z.write(os.path.join(OUT, word, f), f"{word}/{f}")
                n += 1
    print(f"  built {ZIP}  ({n} clips, {os.path.getsize(ZIP) / 1e6:.1f} MB)")
    os.makedirs(BACKUP_DIR, exist_ok=True)
    backup = os.path.join(BACKUP_DIR, time.strftime("custom_%Y%m%d_%H%M%S.zip"))
    shutil.copy2(ZIP, backup)
    print(f"  backup copy: {backup}")
    print("  -> upload custom.zip at cell 3 of VoiceGuard_Training.ipynb")
    print("  -> ALSO copy it to Google Drive / your phone so it is never lost again")


def progress():
    print()
    for group, items in (("required", REQUIRED), ("optional", OPTIONAL)):
        for w, t in items.items():
            h = len(files_in(w))
            bar = "#" * int(20 * min(h, t) / t)
            print(f"  {w:10s} {h:3d}/{t:<3d} {bar:<20s} {'done' if h >= t else ''}  ({group})")
    for w, t in (("_silence_", SILENCE_N), ("_unknown_", UNKNOWN_N)):
        h = len(files_in(w))
        print(f"  {w:10s} {h:3d}/{t:<3d} {'#' * int(20 * min(h, t) / t):<20s} {'done' if h >= t else ''}  (optional)")


# ---------------------------------------------------------------- menu
def main():
    if "--clean" in sys.argv:
        clean_all()
        return
    try:
        dev = sd.query_devices(kind="input")
    except Exception as e:
        sys.exit(f"No microphone found: {e}")
    print(f"Microphone: {dev['name']}")
    print(f"Saving to:  {OUT}")
    with Mic() as mic:
        while True:
            progress()
            print(
                """
  1) Record the {count} custom words ({words})
     {n} clips each - just keep saying the word, ~{mins} min
  2) OPTIONAL: room noise (_silence_) - the notebook simulates rooms itself   ~45 s
  3) OPTIONAL: other words (_unknown_) - helps reject non-commands            ~3 min
  4) OPTIONAL: standard words in your voice (on off up down ... 30 each)      ~10 min
  5) Build custom.zip
  6) Check all clips - move empty ones to rejected/
  q) Quit""".format(
                    count=len(CUSTOM_WORDS),
                    words=" ".join(CUSTOM_WORDS),
                    n=CLIPS_PER_WORD,
                    mins=round(len(CUSTOM_WORDS) * CLIPS_PER_WORD * 1.6 / 60),
                )
            )
            c = input("Choose: ").strip().lower()
            if c == "1":
                for w, t in REQUIRED.items():
                    if not record_word(mic, w, t):
                        break
            elif c == "2":
                record_silence(mic)
            elif c == "3":
                words = OTHER_WORDS[:]
                random.shuffle(words)
                record_word(mic, "_unknown_", UNKNOWN_N, prompts=words)
            elif c == "4":
                for w, t in OPTIONAL.items():
                    if not record_word(mic, w, t):
                        break
            elif c == "5":
                build_zip()
            elif c == "6":
                clean_all()
            elif c == "q":
                break
            mic.flush()


if __name__ == "__main__":
    main()
