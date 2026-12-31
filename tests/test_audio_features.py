import numpy as np
import pytest

from audio_features import MfccExtractor, change_speed

SR = 16000


@pytest.fixture
def tone():
    """One second of two tones with a little noise (made here, not a recording)."""
    t = np.arange(SR) / SR
    noise = np.random.default_rng(0).normal(0, 0.01, SR)
    return (0.4 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1800 * t) + noise).astype(np.float32)


def test_one_second_gives_40_by_51(tone):
    assert MfccExtractor()(tone).shape == (40, 51)


def test_matches_librosa(tone):
    librosa = pytest.importorskip("librosa")
    expected = librosa.feature.mfcc(y=tone, sr=SR, n_mfcc=40, n_fft=512, hop_length=320)
    np.testing.assert_allclose(MfccExtractor()(tone), expected, atol=1e-2)


@pytest.mark.parametrize("rate", [0.82, 0.9, 1.0, 1.1, 1.2])
def test_change_speed_keeps_the_length(tone, rate):
    assert len(change_speed(tone, rate)) == len(tone)
