"""Run every simulation's checks and write its animation to gifs/.

    python render_all.py            # all of them
    python render_all.py l40 pset6  # only files whose names start with these
"""
import importlib
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE / "sims"))
(HERE / "gifs").mkdir(exist_ok=True)

wanted = sys.argv[1:]
for path in sorted((HERE / "sims").glob("*.py")):
    name = path.stem
    if name == "common" or (wanted and not any(name.startswith(w) for w in wanted)):
        continue
    print(f"\n=== {name}")
    importlib.import_module(name).main(save=str(HERE / "gifs" / f"{name}.gif"), show=False)
