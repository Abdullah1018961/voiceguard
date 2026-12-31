"""What each voice command does on Windows (key presses, clipboard, media control, lock)."""

import base64
import ctypes
import os
import queue
import subprocess
import threading
import time
import urllib.parse
import webbrowser


def press(*keys):
    """Press keys together, e.g. press(0x5B, 0x2C) = Win + PrintScreen."""
    for k in keys:
        ctypes.windll.user32.keybd_event(k, 0, 1, 0)
    for k in reversed(keys):
        ctypes.windll.user32.keybd_event(k, 0, 1 | 2, 0)


def open_chrome():
    try:
        os.startfile("chrome")
    except OSError:
        webbrowser.open("https://www.google.com")


def _clipboard():
    u, k = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
    p = ctypes.c_void_p
    u.OpenClipboard.argtypes = [p]
    u.GetClipboardData.restype = p
    u.SetClipboardData.argtypes = [ctypes.c_uint, p]
    u.SetClipboardData.restype = p
    k.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    k.GlobalAlloc.restype = p
    k.GlobalLock.argtypes = [p]
    k.GlobalLock.restype = p
    k.GlobalUnlock.argtypes = [p]
    for _ in range(20):  # another program may be using it for a moment
        if u.OpenClipboard(None):
            return u, k
        time.sleep(0.02)
    raise OSError("clipboard is busy")


def get_clipboard():
    """Text on the clipboard, or None if there is no text."""
    u, k = _clipboard()
    try:
        h = u.GetClipboardData(13)  # 13 = unicode text
        if not h:
            return None
        ptr = k.GlobalLock(h)
        try:
            return ctypes.wstring_at(ptr) if ptr else None
        finally:
            k.GlobalUnlock(h)
    finally:
        u.CloseClipboard()


def set_clipboard(text):
    data = ctypes.create_unicode_buffer(text)
    u, k = _clipboard()
    try:
        u.EmptyClipboard()
        h = k.GlobalAlloc(2, ctypes.sizeof(data))
        ptr = k.GlobalLock(h)
        ctypes.memmove(ptr, data, ctypes.sizeof(data))
        k.GlobalUnlock(h)
        u.SetClipboardData(13, h)
    finally:
        u.CloseClipboard()


def selected_text():
    """Copy the text selected in the current window, then put the old clipboard text back."""
    seq = ctypes.windll.user32.GetClipboardSequenceNumber
    old, before = get_clipboard(), seq()
    press(0x11, 0x2D)  # Ctrl+Insert = copy (Ctrl+C could stop a program in a terminal)
    t0 = time.time()
    while seq() == before:
        if time.time() - t0 > 0.8:
            return ""  # nothing was copied -> nothing selected
        time.sleep(0.02)
    time.sleep(0.05)
    text = get_clipboard() or ""
    if old is not None:
        set_clipboard(old)
    return " ".join(text.split())[:300]


def search_selected():
    text = selected_text()
    if not text:
        return "nothing selected - select some text first, then say SEARCH"
    webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote_plus(text))
    return f'searched Google for "{text[:60]}{"..." if len(text) > 60 else ""}"'


class Media:
    """Real play / pause through Windows' media controls (works in the background, for Chrome, Spotify, players...).
    A hidden PowerShell helper does the talking, so nothing extra has to be installed."""

    SCRIPT = r"""
$ErrorActionPreference = 'Stop'
try {
  Add-Type -AssemblyName System.Runtime.WindowsRuntime
  $as = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
  function Wait-Op($op, $type) { $t = $as.MakeGenericMethod($type).Invoke($null, @($op)); if (-not $t.Wait(2000)) { throw 'timeout' }; $t.Result }
  $M = [Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager,Windows.Media.Control,ContentType=WindowsRuntime]
  $mgr = Wait-Op ($M::RequestAsync()) $M
  [Console]::Out.WriteLine('ready')
} catch { [Console]::Out.WriteLine('error'); exit }
while ($null -ne ($cmd = [Console]::In.ReadLine())) {
  try {
    $all = @($mgr.GetSessions()); $playing = @($all | Where-Object { "$($_.GetPlaybackInfo().PlaybackStatus)" -eq 'Playing' })
    if ($cmd -eq 'ping') { $r = 'pong' }
    elseif ($all.Count -eq 0) { $r = 'none' }
    elseif ($cmd -eq 'pause') {
      if ($playing.Count -eq 0) { $r = 'already' }
      else { $r = 'ok'; foreach ($s in $playing) { if (-not (Wait-Op ($s.TryPauseAsync()) ([bool]))) { $r = 'failed' } } }
    }
    elseif ($cmd -ne 'play') { $r = 'error' }
    elseif ($playing.Count -gt 0) { $r = 'already' }
    else { $s = $mgr.GetCurrentSession(); if ($null -eq $s) { $s = $all[0] }; if (Wait-Op ($s.TryPlayAsync()) ([bool])) { $r = 'ok' } else { $r = 'failed' } }
  } catch { $r = 'error' }
  [Console]::Out.WriteLine($r)
}
"""

    def __init__(self):
        self.proc, self.answers, self.lock = None, queue.Queue(), threading.Lock()

    def start(self):
        code = base64.b64encode(self.SCRIPT.encode("utf-16-le")).decode()
        try:
            self.proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", code],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                creationflags=0x08000000,
            )  # no window
        except OSError:
            return
        threading.Thread(
            target=lambda p: [self.answers.put(line.strip()) for line in p.stdout], args=(self.proc,), daemon=True
        ).start()
        try:
            if self.answers.get(timeout=15) != "ready":
                self.stop()
        except queue.Empty:
            self.stop()

    def ask(self, cmd):
        """ok / already / none (no media open) / failed / error"""
        with self.lock:
            return self._ask(cmd)

    def _ask(self, cmd):
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        if self.proc is None:
            return "error"
        while not self.answers.empty():
            self.answers.get_nowait()
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
            return self.answers.get(timeout=6)
        except (OSError, queue.Empty):
            self.stop()
            return "error"

    def stop(self):
        if self.proc is not None:
            self.proc.kill()
        self.proc = None


MEDIA = Media()


def front_window():
    """(program name, window title) of the window you clicked last"""
    u, k = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
    u.GetForegroundWindow.restype = ctypes.c_void_p
    k.OpenProcess.restype = ctypes.c_void_p
    hwnd = ctypes.c_void_p(u.GetForegroundWindow())
    title = ctypes.create_unicode_buffer(512)
    u.GetWindowTextW(hwnd, title, 512)
    pid = ctypes.c_ulong()
    u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    name = ctypes.create_unicode_buffer(1024)
    size = ctypes.c_ulong(1024)
    h = ctypes.c_void_p(k.OpenProcess(0x1000, False, pid.value))
    if h.value:
        k.QueryFullProcessImageNameW(h, 0, name, ctypes.byref(size))
        k.CloseHandle(h)
    return os.path.basename(name.value).lower(), title.value


def play_media():
    r = MEDIA.ask("play")
    if r == "ok":
        return "playing"
    if r == "already":
        return "already playing"
    program, title = front_window()  # nothing registered yet -> start the player you clicked on
    if "youtube" in title.lower():
        press(0x4B)
        return "pressed K on YouTube (play / pause)"
    if program in ("vlc.exe", "microsoft.media.player.exe", "wmplayer.exe", "video.ui.exe") or (
        program == "applicationframehost.exe" and any(t in title for t in ("Movies & TV", "Films & TV", "Media Player"))
    ):
        press(0x20)
        return "pressed Space in the player (play / pause)"
    if r == "none":
        return "no video or music found - open one and click on it, then say PLAY"
    press(0xB3)
    return "pressed the play / pause media key"


def pause_media():
    r = MEDIA.ask("pause")
    if r == "ok":
        return "paused (say PLAY to continue)"
    if r in ("already", "none"):
        return "nothing is playing"
    press(0xB3)
    return "pressed the play / pause media key"


ACTIONS = {  # word: (description, what to do)
    "chrome": ("open Chrome", open_chrome),
    "search": ("Google the text you have selected", search_selected),
    "screenshot": ("screenshot -> Pictures/Screenshots", lambda: press(0x5B, 0x2C)),
    "lock": ("lock the laptop", lambda: ctypes.windll.user32.LockWorkStation()),
    "play": ("play the video / music", play_media),
    "stop": ("pause the video / music", pause_media),
    "forward": ("right arrow (next slide / skip)", lambda: press(0x27)),
    "backward": ("left arrow (previous slide / back)", lambda: press(0x25)),
    "delete": ("delete what you have selected", lambda: press(0x2E)),
}
NEEDS_YES = {"delete"}  # these only happen after you also say "yes"
