from __future__ import annotations

from typing import Optional, Tuple

from ..features import HandFeatures
from ..hand import Hand

Prediction = Optional[Tuple[str, float]]   # (label, confidence), or None for "no pose"


class PoseClassifier:
    name = "base"

    def classify(self, hand: Hand, feats: HandFeatures) -> Prediction:
        raise NotImplementedError
