"""
VoiceGuard - run the trained model live on this laptop.

    python src/run_voiceguard.py              TEST mode: only shows what it heard, does nothing
    python src/run_voiceguard.py --actions    REAL mode: carries out the commands (Windows)
    python src/run_voiceguard.py --check      runs the model on your recorded clips in custom/
    python src/run_voiceguard.py --conf 0.7   change the minimum confidence (default 0.8)

    python src/run_voiceguard.py --enroll     learns the owner's voice from the clips in custom/
    python src/run_voiceguard.py --secure     only the owner's voice; delete asks for a random digit

A new voiceguard_model.zip in your Downloads folder is only installed after you approve it by its
SHA-256 (see model_installer.py).

Keys while listening:   r = measure the room noise again   p = pause   q = quit
"""

import argparse
import os
import secrets
import sys
import threading
import time

import soundfile as sf

import record_custom as rc  # same microphone code that recorded the training clips
from model_installer import offer_new_model
from speaker_check import SpeakerCheck, enroll
from voice_model import VoiceModel
from windows_actions import ACTIONS, MEDIA, NEEDS_YES

CONFIRM_SECONDS = 8  # time to say "yes" (or the digit) after "delete"
DIGITS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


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


def decide(model, clip, min_conf):
    """(word, confidence, accepted, note) for one clip. The tests in evaluation/ use this too."""
    word, conf, word2, conf2 = model.predict(clip)
    note = f"(2nd: {word2} {conf2:.0%})"
    if conf < min_conf or word == "_unknown_":
        second = model.recheck(clip, word)
        if second:
            word, conf = second
            note = "(second check)"
    return word, conf, conf >= min_conf and not word.startswith("_"), note


def enroll_owner():
    """Make the voiceprint from the clips in custom/. It stays on this laptop."""
    clips = []
    for w in rc.CUSTOM_WORDS:  # 10 clips of each word, spread over the recording
        files = rc.files_in(w)
        for f in files[:: max(1, len(files) // 10)][:10]:
            clips.append(sf.read(os.path.join(rc.OUT, w, f), dtype="float32")[0])
    try:
        enroll(clips).save()
    except ValueError as e:
        sys.exit(f"Cannot enroll: {e}. Record your words first: python src/record_custom.py")
    print(f"Voiceprint made from {len(clips)} clips. Start with --secure to use it.")


def listen(model, min_conf, do_actions, owner=None):
    """owner = a SpeakerCheck: then only that voice is accepted, and delete asks for a random digit."""
    print()
    if do_actions:
        print("REAL mode - commands WILL be carried out")
    else:
        print("TEST mode - only shows what it hears (add --actions to carry out commands)")
    if owner:
        print("SECURE - only the enrolled voice is accepted")
    for w, (what, _) in ACTIONS.items():
        if w in model.labels:
            print(f"  {w:11s} {what}" + ("   (must be confirmed)" if w in NEEDS_YES else ""))
    print(f"Minimum confidence {min_conf:.0%}.   r = measure room again   p = pause   q = quit\n")
    waiting, waiting_until, answer, bad = None, 0.0, "yes", 0
    with rc.Mic() as mic:
        noise = quiet_room = rc.calibrate(mic)
        mic.flush()
        print("Listening... say a command.\n")
        while True:
            status, val = rc.capture(mic, noise)
            if waiting and time.time() > waiting_until:
                print(f"  {waiting}: cancelled, no {answer.upper()} heard in time")
                waiting = None
            if status == "key":
                if val == "q":
                    return
                if waiting:
                    print(f"  {waiting}: cancelled")
                    waiting = None
                if val == "r":
                    noise = rc.calibrate(mic)
                if val == "p":
                    input("paused - press Enter to continue...")
                    rc.clear_keys()
                if val in ("r", "p"):
                    mic.flush()
                continue
            if status == "bad":
                if waiting:  # unclear speech is not a yes
                    print(f"  {waiting}: cancelled, that was not a clear {answer.upper()}")
                    waiting = None
                bad += 1
                if bad >= 4:  # room got louder -> adapt
                    print("  (lots of background sound)")
                    noise = rc.calibrate(mic)
                    mic.flush()
                    bad = 0
                continue
            if status == "timeout" and noise > 1.5 * quiet_room:  # quieter again -> do not stay half deaf
                noise = rc.calibrate(mic)
                mic.flush()
            if status != "ok":
                continue
            bad = 0
            word, conf, accepted, note = decide(model, val, min_conf)
            line = f"  {word:12s} {conf:4.0%}   {note}"
            if accepted and owner:
                accepted, score = owner.is_owner(val)
                line += f"   voice {score:.2f}" + ("" if accepted else " = not the owner")
            if waiting:  # only a clear, accepted answer confirms; everything else cancels
                command, waiting = waiting, None
                if accepted and word == answer:
                    print(line)
                    run(command, do_actions)
                else:
                    print(f"{line}\n  {command}: cancelled, that was not a clear {answer.upper()}")
                continue
            if not accepted:
                print(line + "   ignored")
                continue
            if word not in ACTIONS:
                print(line + "   (no action for this word)")
                continue
            print(line)
            if word in NEEDS_YES:
                # a random digit cannot be prepared on a recording, a "yes" can
                answer = secrets.choice(DIGITS) if owner else "yes"
                what = ACTIONS[word][0]
                print(f"     say {answer.upper()} within {CONFIRM_SECONDS} s to {what}  (anything else = cancel)")
                rc.tick(mic)  # short sound = "now answer"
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
    a.add_argument("--enroll", action="store_true", help="make a voiceprint of the owner from custom/")
    a.add_argument("--secure", action="store_true", help="accept only the enrolled voice, random digit for delete")
    args = a.parse_args()
    if args.enroll:
        enroll_owner()
        return
    owner = SpeakerCheck.load() if args.secure else None
    if args.secure and owner is None:
        sys.exit("No voiceprint yet. Run: python src/run_voiceguard.py --enroll")
    offer_new_model()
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
            listen(model, args.conf, args.actions, owner)
        except KeyboardInterrupt:
            pass
        finally:
            MEDIA.stop()
        print("Bye.")


if __name__ == "__main__":
    main()
