"""Route centerline for the margin-erosion term: the densified, lane-following route path (world x, y) that the ego is
meant to track. Built once per route from the OpenDRIVE map (same `densify` the scene placement uses, which fills the
junction gaps the route XML leaves) and cached to a small .npy, so the objective stays carla-free at scoring time.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import config

CACHE = config.ROOT / "routes_centerline"


def centerline(rid):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{int(rid):03d}.npy"
    if f.exists():
        return np.load(f)
    from . import bev  # imports carla
    from .scene import densify, route_polyline
    xml = bev.route_xml(rid)
    town = ET.parse(xml).getroot().find("route").get("town")
    pts = densify(bev.town_map(town), route_polyline(xml))[:, :2]
    np.save(f, pts)
    return pts


if __name__ == "__main__":
    import sys
    for rid in (sys.argv[1:] or config.POOL):
        print(rid, centerline(rid).shape)
