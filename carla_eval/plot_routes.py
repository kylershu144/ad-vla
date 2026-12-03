"""Bird's-eye view of the curated route set (optionally with the paths a run actually drove).

  PYTHONPATH=~/carla/Carla-1.0-Linux-Shipping/PythonAPI/carla \\
    .venv/bin/python carla_eval/plot_routes.py [--run results/clean_curated] [--out results/route_maps]

Writes <out>/routes_overview.png (all routes on one map) and <out>/routes_grid.png (one panel per
route; with --run, the ego's driven path is overlaid as a dark dashed line).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import carla  # noqa: E402
from agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: E402
from run_eval import trace_route  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
# Reference categorical palette, first three slots (validated all-pairs in light mode).
CAT_COLOR = {"straight": "#257de0", "left": "#f47230", "right": "#00b894"}
TEXT, TEXT2, ROAD, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"


def road_polylines(cmap, step=2.0):
    """Centerlines of every driving lane, one polyline per topology segment."""
    lines = []
    for s, e in cmap.get_topology():
        pts, wp = [s.transform.location], s
        for _ in range(500):
            if wp.transform.location.distance(e.transform.location) < step:
                break
            nxt = wp.next(step)
            if not nxt:
                break
            wp = nxt[0]
            pts.append(wp.transform.location)
        pts.append(e.transform.location)
        lines.append(np.array([[p.x, p.y] for p in pts]))
    return lines


def draw_roads(ax, roads, lw=1.0):
    for ln in roads:
        ax.plot(ln[:, 0], ln[:, 1], color=ROAD, lw=lw, solid_capstyle="round", zorder=1)


def draw_route(ax, xy, color, lw=2.0, label_text=None):
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=3)
    # start: circle with a surface ring; end: square with a surface ring
    ax.scatter(*xy[0], s=46, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4)
    ax.scatter(*xy[-1], s=40, marker="s", color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4)
    # direction arrow at mid-route
    k = len(xy) // 2
    ax.annotate("", xy=xy[min(k + 2, len(xy) - 1)], xytext=xy[k],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=11), zorder=4)
    if label_text is not None:
        ax.annotate(label_text, xy[0], xytext=(4, 4), textcoords="offset points", fontsize=8,
                    color=TEXT, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85))


def style(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.invert_yaxis()          # CARLA y points "down" on the top-down map
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_facecolor(SURFACE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default=str(REPO / "carla_eval/routes/town10_curated.json"))
    ap.add_argument("--run", default=None, help="run dir with route_XX/log.json to overlay driven paths")
    ap.add_argument("--out", default=str(REPO / "results/route_maps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    client = carla.Client("localhost", 2000)
    client.set_timeout(60)
    cmap = client.get_world().get_map()
    grp = GlobalRoutePlanner(cmap, 2.0)
    roads = road_polylines(cmap)
    allpts = np.concatenate(roads)
    pad = 10
    xlim = (allpts[:, 0].min() - pad, allpts[:, 0].max() + pad)
    ylim = (allpts[:, 1].min() - pad, allpts[:, 1].max() + pad)

    specs = json.loads(Path(args.routes).read_text())["routes"]
    routes = {}
    for sp in specs:
        r = trace_route(grp, carla.Location(**{k: sp["start"][k] for k in "xyz"}), carla.Location(**sp["end"]))
        routes[sp["id"]] = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in r])

    driven = {}
    if args.run:
        for sp in specs:
            f = Path(args.run) / f"route_{sp['id']:02d}" / "log.json"
            if f.exists():
                L = json.loads(f.read_text())
                res = json.loads((f.parent / "result.json").read_text()) if (f.parent / "result.json").exists() else {}
                driven[sp["id"]] = (np.array([[s["x"], s["y"]] for s in L]), res)

    # ---- overview
    fig, ax = plt.subplots(figsize=(10, 9), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    draw_roads(ax, roads)
    for sp in specs:
        draw_route(ax, routes[sp["id"]], CAT_COLOR[sp["category"]], label_text=str(sp["id"]))
    style(ax, xlim, ylim)
    handles = [plt.Line2D([], [], color=c, lw=2, label=f"{k} ({sum(s['category'] == k for s in specs)})")
               for k, c in CAT_COLOR.items()]
    handles += [plt.Line2D([], [], ls="", marker="o", color=TEXT2, label="start"),
                plt.Line2D([], [], ls="", marker="s", color=TEXT2, label="end")]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT)
    ax.set_title(f"Curated routes, {specs[0]['town']} ({len(specs)} routes, 150-250 m)",
                 loc="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "routes_overview.png", facecolor=SURFACE)
    plt.close(fig)

    # ---- small multiples
    n = len(specs)
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 3.5), dpi=130)
    fig.patch.set_facecolor(SURFACE)
    for ax, sp in zip(axes.flat, specs):
        draw_roads(ax, roads, lw=0.6)
        draw_route(ax, routes[sp["id"]], CAT_COLOR[sp["category"]], lw=2.2)
        title = f"{sp['id']}  {sp['category']} {sp['maneuvers']}  {sp['length_m']:.0f} m\n{sp['weather']['name']}"
        if sp["id"] in driven:
            xy, res = driven[sp["id"]]
            ax.plot(xy[:, 0], xy[:, 1], color=TEXT, lw=1.2, ls=(0, (3, 2)), zorder=5)
            if res:
                title += f"  |  {res['status']}  DS {res['driving_score']:.0f}"
        # zoom to the route with margin
        pts = routes[sp["id"]] if sp["id"] not in driven else np.vstack([routes[sp["id"]], driven[sp["id"]][0]])
        cx, cy = pts.mean(0)
        half = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) / 2 + 25
        style(ax, (cx - half, cx + half), (cy - half, cy + half))
        ax.set_title(title, fontsize=8.5, color=TEXT, loc="left")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    if driven:
        fig.legend(handles=[plt.Line2D([], [], color=TEXT, lw=1.2, ls=(0, (3, 2)), label=f"driven path ({Path(args.run).name})")]
                   + [plt.Line2D([], [], color=c, lw=2, label=k) for k, c in CAT_COLOR.items()],
                   loc="upper right", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97) if driven else None)
    fig.savefig(out / "routes_grid.png", facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out / 'routes_overview.png'} and {out / 'routes_grid.png'}")


if __name__ == "__main__":
    main()
