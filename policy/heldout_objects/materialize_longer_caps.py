"""The method's builder (scripts/materialize_asset.py) with the five level caps of the decomposition cascade
(affordcraft/build.py DECOMPOSITION_CASCADE) multiplied by 1.25: 90 -> 112.5, 90 -> 112.5, 90 -> 112.5, 120 -> 150,
170 -> 212.5 s. Used only for the category-random control (category_random.py, with a 2,500 s budget instead of 2,000 s);
every other setting is the builder's own.
usage: as scripts/materialize_asset.py (--request --output --cache --budget-seconds)"""

import runpy, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import affordcraft.build as build_module

LONGER = {90: 112.5, 120: 150, 170: 212.5}
caps = [level["cap_seconds"] for level in build_module.DECOMPOSITION_CASCADE]
if caps != [90, 90, 90, 120, 170]:
    raise SystemExit(f"unexpected level caps {caps}")
build_module.DECOMPOSITION_CASCADE = tuple(
    dict(level, cap_seconds=LONGER[level["cap_seconds"]]) for level in build_module.DECOMPOSITION_CASCADE
)
runpy.run_path(str(REPO / "scripts" / "materialize_asset.py"), run_name="__main__")
