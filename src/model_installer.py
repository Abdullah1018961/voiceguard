"""Install a newly trained model from Downloads, but only after the user approves exactly that file.

A model file decides what the laptop does, so a zip that happens to lie in Downloads is not trusted.
The user must enter the SHA-256 that was shown where the zip was made (Colab) or published (GitHub release).
"""

import glob
import hashlib
import io
import json
import os
import shutil
import tempfile
import time
import zipfile

from record_custom import BACKUP_DIR
from voice_model import MODEL_DIR

DOWNLOADS = os.path.join(os.path.expanduser("~"), "Downloads")
NEEDED = ("voiceguard_model.keras", "config.json")
MAX_BYTES = 100_000_000


def newest_zip(folder):
    zips = glob.glob(os.path.join(folder, "voiceguard_model*.zip"))
    return max(zips, key=os.path.getmtime) if zips else None


def seen_file(model_dir):
    return os.path.join(model_dir, "seen_zips.txt")


def already_seen(digest, model_dir):
    """True if this exact zip was installed or refused before, so the app does not ask at every start."""
    if not os.path.exists(seen_file(model_dir)):
        return False
    with open(seen_file(model_dir), encoding="utf-8") as f:
        return digest in f.read().split()


def remember(digest, model_dir):
    with open(seen_file(model_dir), "a", encoding="utf-8") as f:
        f.write(digest + "\n")


def back_up_current(model_dir, backup_dir):
    """Zip the model that is about to be replaced. Returns the path, or None if there is no model yet."""
    files = [n for n in NEEDED if os.path.exists(os.path.join(model_dir, n))]
    if not files:
        return None
    os.makedirs(backup_dir, exist_ok=True)
    path = os.path.join(backup_dir, time.strftime("old_model_%Y%m%d_%H%M%S.zip"))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for n in files:
            z.write(os.path.join(model_dir, n), n)
    return path


def install(data, model_dir, backup_dir):
    """Check the zip, back up the old model, then replace it. Raises ValueError if the zip is not a model."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if not set(NEEDED) <= set(z.namelist()):
                raise ValueError("it does not contain a complete model")
            if sum(z.getinfo(n).file_size for n in NEEDED) > MAX_BYTES:
                raise ValueError("it is far too big for this model")
            new = {n: z.read(n) for n in NEEDED}
        json.loads(new["config.json"])["labels"]
    except (zipfile.BadZipFile, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"it is damaged ({e})") from e
    os.makedirs(model_dir, exist_ok=True)
    backup = back_up_current(model_dir, backup_dir)
    with tempfile.TemporaryDirectory(dir=model_dir) as tmp:  # write everything first, then swap
        for n, content in new.items():
            with open(os.path.join(tmp, n), "wb") as f:
                f.write(content)
        for n in NEEDED:
            shutil.move(os.path.join(tmp, n), os.path.join(model_dir, n))
    return backup


def offer_new_model(downloads=DOWNLOADS, model_dir=MODEL_DIR, backup_dir=BACKUP_DIR, ask=input):
    """Returns True if a new model was installed."""
    path = newest_zip(downloads)
    if not path or os.path.getsize(path) > MAX_BYTES:
        return False
    with open(path, "rb") as f:
        data = f.read()  # hash and install the same bytes, so the file cannot be swapped in between
    digest = hashlib.sha256(data).hexdigest()
    if already_seen(digest, model_dir):
        return False
    print(f"\nFound a model that is not installed: {path}  ({len(data) / 1e6:.1f} MB)")
    print("To install it, paste the SHA-256 shown where you made or downloaded it.")
    typed = ask("SHA-256 (just Enter = do not install): ").strip().lower()
    if not typed:
        print("Not installed. I will not ask about this file again.")
        remember(digest, model_dir)
        return False
    if typed != digest:
        print(f"NOT installed: the SHA-256 is different, so this is not the file you expect.\n  this file: {digest}")
        return False
    try:
        backup = install(data, model_dir, backup_dir)
    except ValueError as e:
        print(f"NOT installed: {e}")
        return False
    remember(digest, model_dir)
    print("New model installed." + (f" The old one is saved in {backup}" if backup else ""))
    return True
