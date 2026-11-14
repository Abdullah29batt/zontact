"""Shot features for the xG model.

StatsBomb pitch coordinates: 120 x 80, attacking towards x = 120,
so the centre of the goal is at (120, 40).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GOAL_X, GOAL_Y = 120.0, 40.0
FEATURES = ["distance", "angle", "is_header", "is_open_play"]


def shot_features(shots: pd.DataFrame) -> pd.DataFrame:
    """Turn StatsBomb shot events into model features plus the target.

    distance      Euclidean distance from the shot to the centre of the goal
    angle         angle (degrees) between the shot and the goal's centre line;
                  0 = straight in front of goal
    is_header     1 if the shot was a header
    is_open_play  1 if shot_type is "Open Play" (0 for free kicks, penalties, ...)
    goal          target: 1 if the shot was scored
    """
    x = shots["location"].str[0].astype(float)
    y = shots["location"].str[1].astype(float)
    out = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "distance": np.sqrt((GOAL_X - x) ** 2 + (GOAL_Y - y) ** 2),
            "angle": np.degrees(np.arctan2(np.abs(GOAL_Y - y), GOAL_X - x)),
            "is_header": (shots["shot_body_part"] == "Head").astype(int),
            "is_open_play": (shots["shot_type"] == "Open Play").astype(int),
            "goal": (shots["shot_outcome"] == "Goal").astype(int),
        }
    )
    if "shot_statsbomb_xg" in shots:
        out["statsbomb_xg"] = shots["shot_statsbomb_xg"].astype(float)
    return out.reset_index(drop=True)
