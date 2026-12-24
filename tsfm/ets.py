"""AutoETS reference for the TSFM pilot; run with the statsforecast environment."""
import sys

sys.path.insert(0, "/home/claude/monoculture/experiments")
from common import Timer, load_items, save  # noqa: E402
from forecast_venv import stats  # noqa: E402

items = load_items()
with Timer() as t:
    out = stats(items, only=["auto-ets"])
save("auto-ets", items, out["auto-ets"], t.seconds)
