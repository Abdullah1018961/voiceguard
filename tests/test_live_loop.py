"""The live loop, driven by a scripted microphone and model, so nothing real is pressed or deleted."""

import pytest

import run_voiceguard as app


class FakeMic:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def flush(self):
        return None


class FakeModel:
    labels = ("delete", "yes", "no", "chrome", "seven", "_unknown_")

    def predict(self, heard):
        word, confidence = heard
        return word, confidence, "no", 0.0

    def recheck(self, clip, heard):
        return None


@pytest.fixture
def say(monkeypatch):
    """say(("delete", 0.95), ("yes", 0.95)) runs the loop and returns the actions that were carried out."""
    done = []

    def play(*words, do_actions=True, owner=None):
        # a word is (text, confidence); a plain string is a capture status such as "bad" or "timeout"
        script = iter([(w, None) if isinstance(w, str) else ("ok", w) for w in words] + [("key", "q")])
        monkeypatch.setattr(app.rc, "Mic", FakeMic)
        monkeypatch.setattr(app.rc, "calibrate", lambda mic: 0.001)
        monkeypatch.setattr(app.rc, "tick", lambda mic: None)
        monkeypatch.setattr(app.rc, "capture", lambda mic, noise: next(script))
        monkeypatch.setattr(app, "ACTIONS", {w: (f"do {w}", lambda w=w: done.append(w)) for w in ("delete", "chrome")})
        app.listen(FakeModel(), 0.8, do_actions, owner)
        return done

    return play


def test_confident_command_runs(say):
    assert say(("chrome", 0.95)) == ["chrome"]


def test_low_confidence_is_ignored(say):
    assert say(("chrome", 0.79)) == []


def test_unknown_word_is_ignored(say):
    assert say(("_unknown_", 0.99)) == []


def test_delete_waits_for_yes(say):
    assert say(("delete", 0.95)) == []


def test_delete_runs_after_yes(say):
    assert say(("delete", 0.95), ("yes", 0.95)) == ["delete"]


def test_anything_else_cancels_delete(say):
    assert say(("delete", 0.95), ("no", 0.95), ("yes", 0.95)) == []


def test_test_mode_never_acts(say):
    assert say(("chrome", 0.95), do_actions=False) == []


def test_yes_after_the_time_limit_does_not_delete(say, monkeypatch):
    # every look at the clock is 9 seconds later, so "yes" comes after the 8 second limit
    clock = iter(range(0, 1000, app.CONFIRM_SECONDS + 1))
    monkeypatch.setattr(app.time, "time", lambda: next(clock))
    assert say(("delete", 0.95), ("yes", 0.95)) == []


@pytest.mark.parametrize("unclear", [("yes", 0.5), ("_unknown_", 0.99), ("_silence_", 0.9), "bad"])
def test_unclear_speech_cancels_delete(say, unclear):
    assert say(("delete", 0.95), unclear, ("yes", 0.95)) == []


def test_delete_can_be_said_again_after_a_cancel(say):
    assert say(("delete", 0.95), "bad", ("delete", 0.95), ("yes", 0.95)) == ["delete"]


def test_silence_alone_does_not_cancel_before_the_time_is_up(say):
    assert say(("delete", 0.95), "timeout", ("yes", 0.95)) == ["delete"]


class Owner:
    """Accepts every clip except those with confidence 0.91, which stand for another person."""

    def is_owner(self, clip):
        return clip[1] != 0.91, 0.8


def test_secure_mode_refuses_other_voices(say):
    assert say(("chrome", 0.91), owner=Owner()) == []
    assert say(("chrome", 0.95), owner=Owner()) == ["chrome"]


def test_secure_delete_needs_the_random_digit(say, monkeypatch):
    monkeypatch.setattr(app.secrets, "choice", lambda digits: "seven")
    assert say(("delete", 0.95), ("yes", 0.95), owner=Owner()) == []  # what a recording would play
    assert say(("delete", 0.95), ("seven", 0.91), owner=Owner()) == []  # right digit, wrong person
    assert say(("delete", 0.95), ("seven", 0.95), owner=Owner()) == ["delete"]


def test_measures_the_room_again_when_it_is_quiet_again(say, monkeypatch):
    levels, used = iter([0.001, 0.1, 0.001]), []
    monkeypatch.setattr(app.time, "time", lambda: 0)
    script = iter([("bad", "")] * 4 + [("timeout", None), ("key", "q")])
    say()  # installs the fake microphone
    monkeypatch.setattr(app.rc, "calibrate", lambda mic: next(levels))
    monkeypatch.setattr(app.rc, "capture", lambda mic, noise: used.append(noise) or next(script))
    app.listen(FakeModel(), 0.8, False)
    assert used == [0.001] * 4 + [0.1, 0.001]
