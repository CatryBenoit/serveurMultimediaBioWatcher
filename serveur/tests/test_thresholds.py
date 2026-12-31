"""Seuil « sûr » propre à une classe : les coups de feu sont signalés dès 61 %, les autres sons à 75 %."""

import numpy as np
import pytest

from mediaserver.analysis import STATUS_DETECTED, STATUS_NOTHING, STATUS_TO_VERIFY, _decide
from mediaserver.config import DEFAULT_THRESHOLDS, Config, Thresholds

LABELS = ["background", "coup_de_feu", "moteur", "tronconneuse"]


def decide(label: str, confidence: float, thresholds: Thresholds = DEFAULT_THRESHOLDS["sound"]) -> str:
    scores = np.zeros(len(LABELS))
    scores[0], scores[LABELS.index(label)] = 1 - confidence, confidence
    return _decide("sound", LABELS, scores, thresholds)[0]


@pytest.mark.parametrize("label, confidence, status", [
    ("coup_de_feu", 0.39, STATUS_NOTHING),
    ("coup_de_feu", 0.60, STATUS_TO_VERIFY),
    ("coup_de_feu", 0.61, STATUS_DETECTED),
    ("tronconneuse", 0.74, STATUS_TO_VERIFY),
    ("tronconneuse", 0.75, STATUS_DETECTED),
    ("moteur", 0.74, STATUS_TO_VERIFY),
])
def test_only_gunshots_have_a_lower_threshold(label, confidence, status):
    assert decide(label, confidence) == status


def test_without_label_threshold_the_task_value_is_used():
    assert decide("coup_de_feu", 0.70, Thresholds(report=0.40, confident=0.75)) == STATUS_TO_VERIFY


def test_environment_changes_only_gunshots(monkeypatch):
    monkeypatch.setenv("MEDIA_COUP_DE_FEU_CONFIDENT", "0.7")
    sound = Config.from_env().thresholds["sound"]
    assert (sound.confident_for("coup_de_feu"), sound.confident_for("moteur")) == (0.7, 0.75)


def test_default_environment_keeps_gunshots_at_61(monkeypatch):
    monkeypatch.delenv("MEDIA_COUP_DE_FEU_CONFIDENT", raising=False)
    assert Config.from_env().thresholds["sound"].confident_for("coup_de_feu") == 0.61
