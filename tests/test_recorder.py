import numpy as np
import pytest

import record_custom as rc


def burst(seconds, at, length=0.4):
    y = np.zeros(int(seconds * rc.SR), np.float32)
    i, n = int(at * rc.SR), int(length * rc.SR)
    y[i : i + n] = 0.3 * np.sin(2 * np.pi * 300 * np.arange(n) / rc.SR)
    return y


def test_silence_is_rejected():
    ok, message = rc.clip_quality(np.zeros(rc.SR, np.float32))
    assert not ok and "no clear word" in message


def test_a_word_is_accepted():
    ok, _ = rc.clip_quality(burst(1.0, 0.3))
    assert ok


def test_word_is_centred_in_one_second():
    clip = rc.loudest_second(burst(2.0, 1.1))
    centre = np.average(np.arange(len(clip)), weights=clip**2) / rc.SR
    assert len(clip) == rc.SR
    assert centre == pytest.approx(0.5, abs=0.05)


def test_somebody_talking_does_not_raise_the_room_level_much():
    quiet = np.random.default_rng(0).normal(0, 0.001, rc.SR)
    talking = quiet + burst(1.0, 0.2, 0.6)
    assert rc.room_level(talking) < 2 * rc.room_level(quiet)
