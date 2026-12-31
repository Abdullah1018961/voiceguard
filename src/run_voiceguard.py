"""
VoiceGuard - run the trained model live on this laptop.

    python src/run_voiceguard.py              TEST mode: only shows what it heard, does nothing
    python src/run_voiceguard.py --actions    REAL mode: carries out the commands (Windows)
    python src/run_voiceguard.py --check      runs the model on your recorded clips in custom/
    python src/run_voiceguard.py --conf 0.7   change the minimum confidence (default 0.8)

A newer voiceguard_model.zip in your Downloads folder is unpacked to model/ automatically,
with a dated backup in Documents/VoiceGuard_backup.

Keys while listening:   r = measure the room noise again   p = pause   q = quit
"""

import argparse
import glob
import os
import shutil
import threading
import time
import zipfile

import soundfile as sf

import record_custom as rc  # same microphone code that recorded the training clips
from voice_model import MODEL_DIR, ROOT, VoiceModel
from windows_actions import ACTIONS, MEDIA, NEEDS_YES

DOWNLOADS = os.path.join(os.path.expanduser("~"), "Downloads")
CONFIRM_SECONDS = 8  # time to say "yes" after "delete"


def install_newest_zip():
    """If Downloads has a newer voiceguard_model.zip than model/, unpack it and keep a backup."""
    zips = glob.glob(os.path.join(DOWNLOADS, "voiceguard_model*.zip")) + glob.glob(
        os.path.join(ROOT, "voiceguard_model*.zip")
    )
    if not zips:
        return
    newest = max(zips, key=os.path.getmtime)
    stamp = os.path.join(MODEL_DIR, "installed_from.txt")
    ident = f"{newest}|{os.path.getmtime(newest)}|{os.path.getsize(newest)}"
    if os.path.exists(stamp):
        with open(stamp, encoding="utf-8") as f:
            if f.read() == ident:
                return
    with zipfile.ZipFile(newest) as z:
        names = z.namelist()
        if "voiceguard_model.keras" not in names or "config.json" not in names:
            print(f"! {newest} is not a complete model zip - ignoring it")
            return
        os.makedirs(MODEL_DIR, exist_ok=True)
        for n in ("voiceguard_model.keras", "config.json", "confusion_matrix.png", "training_curves.png"):
            if n in names:
                z.extract(n, MODEL_DIR)
    os.makedirs(rc.BACKUP_DIR, exist_ok=True)
    backup = os.path.join(
        rc.BACKUP_DIR, time.strftime("voiceguard_model_%Y%m%d_%H%M%S.zip", time.localtime(os.path.getmtime(newest)))
    )
    shutil.copy2(newest, backup)
    with open(stamp, "w", encoding="utf-8") as f:
        f.write(ident)
    print(f"New model installed from {newest}\nBackup copy: {backup}")


def check(model):
    print("\nYour recorded clips (most were used for training, so expect high numbers here):")
    total = right = 0
    for w in sorted(os.listdir(rc.OUT)) if os.path.isdir(rc.OUT) else []:
        if w not in model.labels or not rc.files_in(w):
            continue
        clips = [sf.read(os.path.join(rc.OUT, w, f), dtype="float32")[0] for f in rc.files_in(w)]
        got = [model.labels[i] for i in model.predict_many(clips).argmax(1)]
        ok = sum(g == w for g in got)
        total += len(got)
        right += ok
        wrong = sorted({g for g in got if g != w})
        print(f"  {w:12s} {ok:3d}/{len(got):<3d} {'confused with: ' + ', '.join(wrong) if wrong else ''}")
    print(f"  TOTAL {right}/{total}" if total else "  no clips found in custom/")


def listen(model, min_conf, do_actions):
    print(
        "\n"
        + (
            "REAL mode - commands WILL be carried out"
            if do_actions
            else "TEST mode - only shows what it hears (add --actions to carry out commands)"
        )
    )
    for w, (what, _) in ACTIONS.items():
        if w in model.labels:
            print(f"  {w:11s} {what}" + ("   (then say YES to confirm)" if w in NEEDS_YES else ""))
    print(f"Minimum confidence {min_conf:.0%}.   r = measure room again   p = pause   q = quit\n")
    waiting, waiting_until, bad = None, 0.0, 0
    with rc.Mic() as mic:
        noise = rc.calibrate(mic)
        mic.flush()
        print("Listening... say a command.\n")
        while True:
            status, val = rc.capture(mic, noise)
            if status == "key":
                if val == "q":
                    return
                if val == "r":
                    noise = rc.calibrate(mic)
                if val == "p":
                    input("paused - press Enter to continue...")
                    rc.clear_keys()
                if val in ("r", "p"):
                    mic.flush()
                continue
            if status == "bad":
                bad += 1
                if bad >= 4:  # room got louder -> adapt
                    print("  (lots of background sound)")
                    noise = rc.calibrate(mic)
                    mic.flush()
                    bad = 0
                continue
            if status != "ok":
                continue
            bad = 0
            word, conf, word2, conf2 = model.predict(val)
            line = f"  {word:12s} {conf:4.0%}   (2nd: {word2} {conf2:.0%})"
            if conf < min_conf or word == "_unknown_":
                second = model.recheck(val, word)
                if second:
                    word, conf = second
                    line = f"  {word:12s} {conf:4.0%}   (second check)"
            if waiting and time.time() > waiting_until:
                print(f"  {waiting}: cancelled, no YES heard")
                waiting = None
            if word.startswith("_") or conf < min_conf:
                print(line + "   ignored")
                continue
            if waiting:
                if word == "yes":
                    print(line)
                    word, waiting = waiting, None
                    run(word, do_actions)
                    continue
                print(f"  {waiting}: cancelled")
                waiting = None
            if word not in ACTIONS:
                print(line + "   (no action for this word)")
                continue
            print(line)
            if word in NEEDS_YES:
                print(f"     say YES within {CONFIRM_SECONDS} s to {ACTIONS[word][0]}  (anything else = cancel)")
                rc.tick(mic)  # short sound = "now say yes"
                waiting, waiting_until = word, time.time() + CONFIRM_SECONDS
            else:
                run(word, do_actions)


def run(word, do_actions):
    what, action = ACTIONS[word]
    if not do_actions:
        print(f"     would: {what}")
        return
    try:
        result = action()
        print(f"     {result}" if isinstance(result, str) else f"     done: {what}")
    except Exception as e:
        print(f"     could not {what}: {e}")


def main():
    a = argparse.ArgumentParser(description="VoiceGuard live")
    a.add_argument("--actions", action="store_true", help="really carry out the commands")
    a.add_argument("--check", action="store_true", help="test the model on the clips in custom/")
    a.add_argument("--conf", type=float, default=0.8, help="minimum confidence 0-1 (default 0.8)")
    args = a.parse_args()
    install_newest_zip()
    model = VoiceModel()
    acc, room = model.cfg.get("test_accuracy"), model.cfg.get("room_test_accuracy")
    print(
        f"Model ready: {len(model.labels)} classes"
        + (f", test accuracy {acc:.1%}" if acc else "")
        + (f", simulated rooms {room:.1%}" if room else "")
    )
    if args.check:
        check(model)
    else:
        if args.actions:
            threading.Thread(target=MEDIA.ask, args=("ping",), daemon=True).start()
        try:
            listen(model, args.conf, args.actions)
        except KeyboardInterrupt:
            pass
        finally:
            MEDIA.stop()
        print("Bye.")


if __name__ == "__main__":
    main()
