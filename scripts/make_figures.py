"""Regenerate the README figures in docs/images/.

    python data/download_data.py   # once
    python scripts/make_figures.py
"""
import io
import sys
from pathlib import Path

import matplotlib
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zontact import plots  # noqa: E402
from zontact.data import load_events, load_match_ids, load_player_labels, load_shots  # noqa: E402
from zontact.features import FEATURES, shot_features  # noqa: E402
from zontact.xg import fit  # noqa: E402

OUT = ROOT / "docs" / "images"
DPI = 100
FINAL_2019 = 22912  # Champions League final 2019, Tottenham vs Liverpool


def save(fig, name: str) -> None:
    """Save as JPEG: the textured grass makes PNGs 1-1.5 MB, JPEG keeps them ~200 KB."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    path = OUT / name
    Image.open(buf).convert("RGB").save(path, quality=85, optimize=True)
    print(f"Saved {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    final = load_events(FINAL_2019)

    save(plots.shot_map(final, flip_team="Liverpool", colors={"Liverpool": "red", "Tottenham Hotspur": "white"},
                        title="Champions League Final 2019\nTottenham vs Liverpool — Shot Map"), "shot_map.jpg")
    save(plots.pass_network(final, team="Liverpool", labels=load_player_labels(FINAL_2019),
                            title="Liverpool Pass Network — CL Final 2019 (First Half)"), "pass_network.jpg")

    # xG map: model fitted on all 490 shots, for illustration (evaluation lives in reproduce_xg.py)
    df = shot_features(load_shots(load_match_ids(11, 27, 20)))
    xg = fit(df).predict_proba(df[FEATURES])[:, 1]
    save(plots.xg_map(df, xg, title="xG Model — Shot Quality Map\nLa Liga 2015/2016 (20 matches)"), "xg_map.jpg")


if __name__ == "__main__":
    main()
