#!/usr/bin/env python3
"""Plot monitor_node CSV metrics: formation error, trajectories, min distances and a GIF demo.

Usage:
    python3 scripts/plot_metrics.py <csv_path> --out-dir docs/assets [--max-gif-frames 120]
"""
import argparse
import csv
import json
import math
from collections import OrderedDict, deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


# ---------------------------------------------------------------- helpers
def parse_pos(entry, default_r=0.4):
    """Normalize a position entry to (x, y, r)."""
    if isinstance(entry, dict):
        x = entry.get("x", entry.get("pos", [None, None])[0] if entry.get("pos") else None)
        y = entry.get("y", entry.get("pos", [None, None])[1] if entry.get("pos") else None)
        r = entry.get("r", entry.get("radius", default_r))
        if x is None or y is None:
            return None
        return (float(x), float(y), float(r))
    if isinstance(entry, (list, tuple)):
        vals = [float(v) for v in entry if isinstance(v, (int, float))]
        if len(vals) >= 2:
            return (vals[0], vals[1], vals[2] if len(vals) >= 3 else default_r)
    return None


def parse_frame(row):
    """Extract leader, followers, obstacles from a CSV row. Returns None to skip."""
    try:
        leader = json.loads(row.get("leader_json") or "{}")
        if not leader:  # skip rows with empty leader_json dict
            return None
        lp = parse_pos(leader, default_r=0.0)
        if lp is None:
            return None
        followers = OrderedDict()
        raw_f = json.loads(row.get("followers_json") or "{}")
        items = raw_f.items() if isinstance(raw_f, dict) else enumerate(raw_f)
        for fid, entry in items:
            p = parse_pos(entry)
            if p is not None:
                followers[str(fid)] = (p[0], p[1])
        obstacles = OrderedDict()
        raw_o = json.loads(row.get("obstacles_json") or "{}")
        items = raw_o.items() if isinstance(raw_o, dict) else enumerate(raw_o)
        for oid, entry in items:
            p = parse_pos(entry)
            if p is not None:
                obstacles[str(oid)] = p
        return {
            "t": float(row["timestamp_s"]),
            "formation": str(row.get("formation_type", "")),
            "leader_id": str(row.get("leader_id", "")),
            "in_transition": str(row.get("in_transition", "")).lower() in ("1", "true", "yes"),
            "rms": float(row.get("rms_error_m") or "nan"),
            "max": float(row.get("max_error_m") or "nan"),
            "min_uav": float(row.get("min_uav_uav_m") or "nan"),
            "min_obs": float(row.get("min_uav_obs_m") or "nan"),
            "lat_mean": float(row.get("latency_mean_ms") or "nan"),
            "leader": (lp[0], lp[1]),
            "followers": followers,
            "obstacles": obstacles,
        }
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def load_csv(path):
    with open(path, newline="") as f:
        frames = [fr for fr in (parse_frame(r) for r in csv.DictReader(f)) if fr is not None]
    if not frames:
        raise SystemExit(f"No valid rows (non-empty leader_json) in {path}")
    t0 = frames[0]["t"]
    for fr in frames:
        fr["elapsed"] = fr["t"] - t0
    return frames


def truthy_spans(flags):
    """Yield (start_idx, end_idx) inclusive spans where flags is True."""
    spans, start = [], None
    for i, v in enumerate(flags):
        if v and start is None:
            start = i
        elif not v and start is not None:
            spans.append((start, i - 1))
            start = None
    if start is not None:
        spans.append((start, len(flags) - 1))
    return spans


def formation_slots(formation, n, spacing=1.2):
    """Local (dx, dy) target slots for n followers in leader frame (+x forward)."""
    slots = []
    f = formation.lower()
    if "line" in f:
        for i in range(n):
            slots.append((-(i + 1) * spacing, 0.0))
    elif "ring" in f or "circle" in f:
        r = max(spacing, 1.0) * max(1.0, n / (2 * math.pi))
        for i in range(n):
            a = 2 * math.pi * i / max(n, 1)
            slots.append((r * math.cos(a), r * math.sin(a)))
    elif "grid" in f or "box" in f:
        cols = max(1, int(math.ceil(math.sqrt(n))))
        for i in range(n):
            slots.append((-spacing * (1 + i // cols), spacing * ((i % cols) - (cols - 1) / 2.0)))
    else:  # default: v / wedge
        for i in range(n):
            k = (i + 1 + 1) // 2
            side = -1.0 if i % 2 == 0 else 1.0
            slots.append((-k * spacing * 0.8, side * k * spacing * 0.8))
    return slots


def heading(prev, cur):
    dx = cur[0] - prev[0]
    dy = cur[1] - prev[1]
    return math.atan2(dy, dx) if (abs(dx) > 1e-9 or abs(dy) > 1e-9) else None


# ---------------------------------------------------------------- plots
def plot_formation_error(frames, out):
    t = np.array([fr["elapsed"] for fr in frames])
    rms = np.array([fr["rms"] for fr in frames])
    mx = np.array([fr["max"] for fr in frames])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, rms, label="RMS error (m)", color="tab:blue", lw=1.5)
    ax.plot(t, mx, label="Max error (m)", color="tab:orange", lw=1.2)
    ax.axhline(0.3, color="red", ls="--", lw=1, label="0.3 m threshold")
    for s, e in truthy_spans([fr["in_transition"] for fr in frames]):
        ax.axvspan(t[s], t[e], color="gray", alpha=0.25, label="in_transition")
    lids = [fr["leader_id"] for fr in frames]
    first = True
    for i in range(1, len(lids)):
        if lids[i] != lids[i - 1]:
            ax.axvline(t[i], color="green", ls=":", lw=1.2,
                       label="leader change" if first else None)
            first = False
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Error (m)")
    ax.set_title("Formation error vs time")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_trajectories(frames, out):
    fig, ax = plt.subplots(figsize=(8, 8))
    lead = [fr["leader"] for fr in frames]
    ax.plot([p[0] for p in lead], [p[1] for p in lead], "b-", lw=2, label="leader")
    ax.plot(lead[0][0], lead[0][1], "go", ms=9, label="start")
    ax.plot(lead[-1][0], lead[-1][1], "rs", ms=9, label="end")
    all_fids = OrderedDict()
    for fr in frames:
        for fid in fr["followers"]:
            all_fids.setdefault(fid, None)
    cmap = plt.get_cmap("tab10")
    for j, fid in enumerate(all_fids):
        pts = [fr["followers"][fid] for fr in frames if fid in fr["followers"]]
        if len(pts) < 2:
            continue
        c = cmap(j % 10)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=1, alpha=0.8, label=f"uav {fid}")
        ax.plot(pts[0][0], pts[0][1], marker="o", color=c, ms=4)
        ax.plot(pts[-1][0], pts[-1][1], marker="s", color=c, ms=4)
    all_o = OrderedDict()
    for fr in frames:
        for oid in fr["obstacles"]:
            all_o.setdefault(oid, fr["obstacles"][oid])
    for j, (oid, pos) in enumerate(all_o.items()):
        c = cmap((j + 5) % 10)
        xs, ys, rs = [], [], []
        for fr in frames:
            if oid in fr["obstacles"]:
                x, y, r = fr["obstacles"][oid]
                xs.append(x); ys.append(y); rs.append(r)
        ax.plot(xs, ys, color=c, lw=1, ls="--", alpha=0.7, label=f"obs {oid}")
        mid = (xs[len(xs) // 2], ys[len(ys) // 2], rs[len(rs) // 2])
        ax.add_patch(plt.Circle(mid[:2], mid[2], color=c, fill=False, lw=1.5))
        ax.add_patch(plt.Circle(mid[:2], mid[2] + 0.5, color=c, fill=False, ls=":", lw=1))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Swarm trajectories")
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_min_distances(frames, out):
    t = np.array([fr["elapsed"] for fr in frames])
    for key, label, thresh, color in (
        ("min_uav", "min UAV-UAV (m)", 1.0, "tab:purple"),
        ("min_obs", "min UAV-obstacle clearance (m)", 0.5, "tab:brown"),
    ):
        vals = np.array([fr[key] for fr in frames], dtype=float)
        m = np.isfinite(vals) & (vals != np.inf)
        plt.plot(t[m], vals[m], label=label, color=color, lw=1.5)
        plt.axhline(thresh, color=color, ls="--", lw=1, label=f"{thresh} m limit")
    plt.xlabel("Elapsed time (s)")
    plt.ylabel("Distance (m)")
    plt.title("Minimum distances vs time")
    plt.legend(loc="best", fontsize=8)
    plt.grid(True, alpha=0.3)
    fig = plt.gcf()
    fig.set_size_inches(10, 5)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- gif
def make_gif(frames, out, max_frames, fps=12, trail_len=30):
    n = len(frames)
    step = max(1, math.ceil(n / max_frames))
    subset = frames[::step]

    all_fids = []
    for fr in frames:
        for fid in fr["followers"]:
            if fid not in all_fids:
                all_fids.append(fid)

    xs = [fr["leader"][0] for fr in frames] + [p[0] for fr in frames for p in fr["followers"].values()]
    ys = [fr["leader"][1] for fr in frames] + [p[1] for fr in frames for p in fr["followers"].values()]
    for fr in frames:
        for _, (x, y, _) in fr["obstacles"].items():
            xs.append(x); ys.append(y)
    pad = 1.0
    xlim = (min(xs) - pad, max(xs) + pad)
    ylim = (min(ys) - pad, max(ys) + pad)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    cmap = plt.get_cmap("tab10")

    lead_tri, = ax.plot([], [], "b^", ms=14)
    follower_dots, = ax.plot([], [], "o", color="tab:green", ms=6, ls="none")
    trails = [ax.plot([], [], color=cmap(j % 10), lw=1, alpha=0.5)[0] for j in range(len(all_fids))]
    slot_crosses, = ax.plot([], [], "kx", ms=8, mew=2, ls="none")
    obs_patches = []

    history = {fid: deque(maxlen=trail_len) for fid in all_fids}
    hud = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=8,
                  bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.85))

    def init():
        for p in obs_patches:
            p.remove()
        obs_patches.clear()
        return []

    def update(i):
        for p in obs_patches:
            p.remove()
        obs_patches.clear()
        fr = subset[i]
        idx = frames.index(fr) if i * step < n else n - 1
        # leader triangle oriented by heading
        h = None
        if i > 0:
            h = heading(subset[i - 1]["leader"], fr["leader"])
        if h is None:
            h = 0.0
        s = 0.6
        pts = np.array([
            fr["leader"][0] + s * math.cos(h), fr["leader"][1] + s * math.sin(h),
            fr["leader"][0] + s * math.cos(h + 2.5), fr["leader"][1] + s * math.sin(h + 2.5),
            fr["leader"][0] + s * math.cos(h - 2.5), fr["leader"][1] + s * math.sin(h - 2.5),
            fr["leader"][0] + s * math.cos(h), fr["leader"][1] + s * math.sin(h),
        ])
        lead_tri.set_data(pts[::2], pts[1::2])
        # followers + trails + target slots
        fx, fy = [], []
        slots = formation_slots(fr["formation"], len(all_fids))
        rot = [[math.cos(h), -math.sin(h)], [math.sin(h), math.cos(h)]]
        sx, sy, cx, cy = [], [], [], []
        for j, fid in enumerate(all_fids):
            if fid in fr["followers"]:
                p = fr["followers"][fid]
                fx.append(p[0]); fy.append(p[1])
                history[fid].append(p)
            if history[fid]:
                trails[j].set_data([q[0] for q in history[fid]], [q[1] for q in history[fid]])
            dx, dy = slots[j] if j < len(slots) else (0, 0)
            sx.append(fr["leader"][0] + rot[0][0] * dx + rot[1][0] * dy)
            sy.append(fr["leader"][1] + rot[0][1] * dx + rot[1][1] * dy)
        follower_dots.set_data(fx, fy)
        slot_crosses.set_data(sx, sy)
        # obstacles
        for _, (x, y, r) in fr["obstacles"].items():
            c1 = plt.Circle((x, y), r, color="red", fill=False, lw=2)
            c2 = plt.Circle((x, y), r + 0.5, color="red", fill=False, ls="--", lw=1)
            ax.add_patch(c1); ax.add_patch(c2)
            obs_patches.extend((c1, c2))
        hud.set_text(
            f"t = {fr['elapsed']:.1f} s\nformation: {fr['formation']}  leader: {fr['leader_id']}\n"
            f"RMS: {fr['rms']:.3f} m | min UAV-UAV: {fr['min_uav']:.2f} m\n"
            f"min obs clearance: {fr['min_obs']:.2f} m | latency: {fr['lat_mean']:.1f} ms"
        )
        return []

    ani = FuncAnimation(fig, update, init_func=init, frames=len(subset),
                        interval=1000.0 / fps, blit=False)
    ani.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="path to monitor_node CSV")
    ap.add_argument("--out-dir", default="docs/assets")
    ap.add_argument("--max-gif-frames", type=int, default=120)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = load_csv(args.csv)

    plot_formation_error(frames, out / "formation_error.png")
    plot_trajectories(frames, out / "trajectories.png")
    plot_min_distances(frames, out / "min_distances.png")
    make_gif(frames, out / "swarm_demo.gif", max_frames=max(1, args.max_gif_frames))

    print(f"Parsed {len(frames)} frames -> {out}")


if __name__ == "__main__":
    main()
