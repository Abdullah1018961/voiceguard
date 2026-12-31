import numpy as np
import pytest

from speaker_check import SpeakerCheck, SpeakerEncoder, enroll, own_limit, speech_only

SR = 16000


@pytest.fixture(scope="module")
def encoder():
    return SpeakerEncoder()


def tones(low, high):
    t = np.arange(SR) / SR
    return (0.3 * np.sin(2 * np.pi * low * t) + 0.1 * np.sin(2 * np.pi * high * t)).astype(np.float32)


def test_same_numbers_as_the_original_pytorch_network(encoder):
    e = encoder(tones(220, 1400))
    assert e.shape == (256,)
    assert np.linalg.norm(e) == pytest.approx(1, abs=1e-5)
    # the six largest values, computed once with PyTorch and Resemblyzer's weights
    largest = [0.2858, 0.2354, 0.2139, 0.1853, 0.1769, 0.1672]
    np.testing.assert_allclose(e[[245, 9, 149, 11, 20, 146]], largest, atol=2e-3)


def test_quiet_edges_are_cut():
    y = np.zeros(SR, np.float32)
    y[6000:10000] = 0.3
    assert 4000 <= len(speech_only(y)) <= 6000


def test_enrolled_sound_is_accepted_and_a_different_one_refused(encoder):
    rng = np.random.default_rng(0)
    clips = [tones(220, 1400) + rng.normal(0, 0.002, SR).astype(np.float32) for _ in range(12)]
    check = enroll(clips, encoder)
    assert check.is_owner(clips[0])[0]
    assert check.score(tones(220, 1400)) > 0.9
    assert not check.is_owner(tones(620, 3100))[0]


def test_limit_refuses_about_a_tenth_of_the_owners_clips():
    rng = np.random.default_rng(1)
    e = 1 + rng.normal(0, 0.3, (200, 256))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    limit, voice = own_limit(e), e.mean(axis=0) / np.linalg.norm(e.mean(axis=0))
    assert np.mean(e @ voice < limit) == pytest.approx(0.10, abs=0.03)


def test_too_few_clips(encoder):
    with pytest.raises(ValueError, match="at least"):
        enroll([tones(220, 1400)] * 3, encoder)


def test_voiceprint_survives_saving(tmp_path, encoder):
    path = tmp_path / "voiceprint.json"
    assert SpeakerCheck.load(path) is None
    check = SpeakerCheck(encoder(tones(220, 1400)), 0.7, encoder)
    check.save(path)
    again = SpeakerCheck.load(path)
    assert again.limit == 0.7
    np.testing.assert_allclose(again.voiceprint, check.voiceprint)
