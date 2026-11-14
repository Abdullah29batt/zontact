import numpy as np
import pandas as pd
import pytest

from zontact.data import short_name
from zontact.features import FEATURES, shot_features


def _shots(rows):
    return pd.DataFrame(rows, columns=["location", "shot_body_part", "shot_type", "shot_outcome"])


def test_distance_and_angle():
    df = shot_features(_shots([
        [[108.0, 40.0], "Right Foot", "Open Play", "Goal"],   # penalty spot, central
        [[120.0, 30.0], "Head", "Open Play", "Saved"],        # on the goal line, 10 wide
        [[110.0, 30.0], "Left Foot", "Free Kick", "Off T"],   # 45 degrees
    ]))
    assert df["distance"].tolist() == pytest.approx([12.0, 10.0, np.sqrt(200)])
    assert df["angle"].tolist() == pytest.approx([0.0, 90.0, 45.0])
    assert df["is_header"].tolist() == [0, 1, 0]
    assert df["is_open_play"].tolist() == [1, 1, 0]
    assert df["goal"].tolist() == [1, 0, 0]
    assert set(FEATURES) <= set(df.columns)


def test_angle_is_symmetric():
    df = shot_features(_shots([
        [[100.0, 30.0], "Right Foot", "Open Play", "Goal"],
        [[100.0, 50.0], "Right Foot", "Open Play", "Goal"],
    ]))
    assert df["angle"].iloc[0] == pytest.approx(df["angle"].iloc[1])
    assert df["distance"].iloc[0] == pytest.approx(df["distance"].iloc[1])


@pytest.mark.parametrize("name, nickname, expected", [
    ("Virgil van Dijk", None, "van Dijk"),
    ("Trent Alexander-Arnold", None, "Alexander-Arnold"),
    ("Fábio Henrique Tavares", "Fabinho", "Fabinho"),
    ("Roberto Firmino Barbosa de Oliveira", "Roberto Firmino", "Firmino"),
])
def test_short_name(name, nickname, expected):
    assert short_name(name, nickname) == expected
