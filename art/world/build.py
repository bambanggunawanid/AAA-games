"""Builds the whole world from nothing, stage by stage.

    python art/world/build.py                 every stage in order
    python art/world/build.py from place      this stage and the ones after it
    python art/world/build.py place light     only the named stages

Each stage is a program of its own, reads what the ones before it left in the work folder (DK_WORK) and stays well under two minutes on two cores.
"""
from __future__ import annotations
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = [("road", ["road.py"]),               # plan, profile, bank, racing line     -> track.json
          ("far", ["land.py", "far"]),                   # 32 m land with its rivers
          ("near", ["land.py", "near"]),                 # near land, evolved with the road in place
          ("detail", ["corridor.py", "detail"]),         # rills, slides, cliffs, sea floor
          ("cut", ["corridor.py", "cut"]),               # cuts, fills, bridge, lot             -> height.png, far_height.png, world.json
          ("sun", ["bake.py", "sun"]),                   # sun and sky                          -> sunvis.png
          ("cover", ["bake.py", "cover"]),               # grass, scrub, dirt, rock             -> control.png
          ("place", ["place.py"]),                       # everything that stands there         -> instances.json, lists in world.json
          ("light", ["bake.py", "light"]),               # shade of the trees                   -> light.png
          ("check", ["check.py"])]


def main():
    names = [k for k, _ in STAGES]; want = sys.argv[1:]
    if want[:1] == ["from"]: want = names[names.index(want[1]):]
    for k in want: assert k in names, f"no stage {k}, there are: {', '.join(names)}"
    t0 = time.time()
    for k, cmd in STAGES:
        if want and k not in want: continue
        t = time.time(); print(f"== {k}", flush=True); code = subprocess.call([sys.executable, os.path.join(HERE, cmd[0]), *cmd[1:]])
        print(f"== {k}: {time.time() - t:.0f} s", flush=True)
        if code: sys.exit(code)
    print(f"world built in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
