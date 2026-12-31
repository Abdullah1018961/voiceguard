import json
import os

import numpy as np
import pytest

from voice_model import MODEL_DIR, VoiceModel
from windows_actions import ACTIONS, NEEDS_YES

SR = 16000


@pytest.fixture(scope="module")
def model():
    return VoiceModel()


def test_config_matches_the_notebook():
    with open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    assert len(cfg["labels"]) == 29
    assert len(cfg["mean"]) == len(cfg["std"]) == cfg["n_mfcc"] == 40
    assert round(cfg["test_accuracy"], 4) == 0.9107
    assert round(cfg["room_test_accuracy"], 4) == 0.8293


def test_network_size(model):
    assert model.net.input_shape == (None, 40, 51, 1)
    assert model.net.count_params() == 103_485


def test_probabilities_sum_to_one(model):
    p = model.predict_many([np.zeros(SR, np.float32), np.ones(SR, np.float32) * 0.01])
    assert p.shape == (2, 29)
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-4)


def test_quiet_noise_is_not_a_command(model):
    quiet = np.random.default_rng(1).normal(0, 0.002, SR).astype(np.float32)
    word, confidence, *_ = model.predict(quiet)
    assert word.startswith("_") or confidence < 0.8


def test_every_action_is_a_word_the_model_knows(model):
    assert set(ACTIONS) <= set(model.labels)
    assert NEEDS_YES <= set(ACTIONS)
    assert "yes" in model.labels
