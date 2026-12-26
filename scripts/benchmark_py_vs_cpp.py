#!/usr/bin/env python3
"""Benchmark python vs cpp swarm follower implementations.

Launches the swarm_formation launch file once per implementation, measures
cmd_vel message latency via an inline ROS 2 collector subprocess and total
follower-node CPU usage via /proc sampling, then writes JSON results and
prints a Markdown comparison table.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

COLLECTOR_SCRIPT = r'''
import json, sys, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import TwistStamped


class Collector(Node):
    def __init__(self, uids, duration_s, warmup_s):
        super().__init__("bench_cmd_vel_latency")
        self.samples = []
        self.warmup_s = warmup_s
        self.duration_s = duration_s
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        for uid in uids:
            self.create_subscription(
                TwistStamped, f"/uav{uid}/cmd_vel",
                self._make_cb(), qos,
            )

    def _make_cb(self):
        def cb(msg):
            stamp_ns = time.time_ns()
            if msg.header.stamp.sec == 0 and msg.header.stamp.nanosec == 0:
                return
            stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            now_ns = time.time_ns()
            self.samples.append((now_ns, stamp_ns))
        return cb


def main():
    duration_s = float(sys.argv[1])
    warmup_s = 3.0
    uids = [1, 2, 3, 4]
    rclpy.init()
    node = Collector(uids, duration_s, warmup_s)
    start = time.monotonic()
    warmup_end = start + warmup_s
    window_end = warmup_end + duration_s
    phase_warmup = True
    while rclpy.ok() and time.monotonic() < window_end:
        rclpy.spin_once(node, timeout_sec=0.05)
        if phase_warmup and time.monotonic() >= warmup_end:
            node.samples.clear()
            phase_warmup = False
    lat_ms = []
    for now_ns, stamp_ns in node.samples:
        lat_ms.append(max(0.0, (now_ns - stamp_ns) / 1e6))
    arr = np.asarray(lat_ms, dtype=np.float64)
    if arr.size == 0:
        stats = {"count": 0, "mean_ms": None, "median_ms": None,
                 "p95_ms": None, "p99_ms": None, "max_ms": None}
    else:
        stats = {
            "count": int(arr.size),
            "mean_ms": float(np.mean(arr)),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "max_ms": float(np.max(arr)),
        }
    print(json.dumps(stats))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
'''


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark python vs cpp followers")
    p.add_argument("--duration", type=float, default=25.0,
                   help="measurement window seconds")
    p.add_argument("--out", default="metrics/benchmark_results.json",
                   help="output JSON path")
    return p.parse_args()


def find_follower_pids():
    """PIDs whose cmdline contains follower_node and (uav or swarm_formation)."""
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as f:
                raw = f.read().replace(b"\x00", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "follower_node" in raw and ("uav" in raw or "swarm_formation" in raw):
            pids.append(int(entry))
    return pids


def read_cpu_time(pid):
    """Total cpu seconds (utime + stime) from /proc/<pid>/stat."""
    try:
        with open(f"/proc/{pid}/stat", "r") as f:
            data = f.read()
        # comm may contain spaces; parse after last ')'
        rest = data[data.rindex(")") + 2:].split()
        utime = float(rest[11])
        stime = float(rest[12])
        return utime + stime
    except (OSError, ValueError, IndexError):
        return None


def sample_cpu_window(pids, duration_s):
    """Sample CPU of pids over duration_s, return (total_pct, per_follower_pct)."""
    clk = os.sysconf("SC_CLK_TCK")
    before = {p: read_cpu_time(p) for p in pids}
    wall_start = time.monotonic()
    time.sleep(duration_s)
    wall = time.monotonic() - wall_start
    after = {p: read_cpu_time(p) for p in pids}
    delta = 0.0
    for p in pids:
        b, a = before.get(p), after.get(p)
        if b is not None and a is not None:
            delta += max(0.0, a - b)
    delta_s = delta / float(clk)
    total_pct = (delta_s / wall) * 100.0 if wall > 0 else 0.0
    per_follower_pct = total_pct / max(1, len(pids))
    return {
        "num_pids": len(pids),
        "total_cpu_pct": total_pct,
        "per_follower_cpu_pct": per_follower_pct,
    }


def run_impl(impl, domain_id, duration_s):
    warmup_s = 3.0
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ROS_DOMAIN_ID"] = str(domain_id)

    launch_env = env
    proc = subprocess.Popen(
        ["ros2", "launch", "swarm_formation", "swarm.launch.py",
         "num_followers:=4", "obstacles:=true", "rviz:=false",
         "scenario:=default", f"follower_impl:={impl}",
         f"domain_id:={domain_id}"],
        env=launch_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    pgid = proc.pid  # start_new_session makes pgid == child pid

    try:
        # warmup before starting both measurements
        time.sleep(warmup_s)
        pids = find_follower_pids()

        collector_env = env
        collector = subprocess.Popen(
            [sys.executable, "-c", COLLECTOR_SCRIPT, str(duration_s)],
            env=collector_env, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True,
        )

        def read_stats():
            try:
                out, _ = collector.communicate(timeout=duration_s + 30.0)
                return json.loads(out.strip().splitlines()[-1])
            except Exception:
                return {"count": 0, "mean_ms": None, "median_ms": None,
                        "p95_ms": None, "p99_ms": None, "max_ms": None}

        cpu_stats = sample_cpu_window(pids, duration_s)
        latency = read_stats()
    finally:
        try:
            os.killpg(pgid, signal.SIGINT)
            proc.wait(timeout=10.0)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                    proc.wait(timeout=5.0)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass

    return {"latency": latency, "cpu": cpu_stats}


def fmt(v, nd=3):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "n/a"


def main():
    args = parse_args()
    duration = args.duration
    results = {}
    for impl, domain_id in [("python", 51), ("cpp", 52)]:
        print(f"[benchmark] running impl={impl} domain_id={domain_id} ...")
        results[impl] = run_impl(impl, domain_id, duration)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "duration_s": duration,
        "num_followers": 4,
        "python": results["python"],
        "cpp": results["cpp"],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))

    pl, cl = results["python"]["latency"], results["cpp"]["latency"]
    pc, cc = results["python"]["cpu"], results["cpp"]["cpu"]
    print()
    print("| Metric | python | cpp |")
    print("|---|---|---|")
    print(f"| msgs (count) | {pl.get('count', 0)} | {cl.get('count', 0)} |")
    for key in ("mean_ms", "median_ms", "p95_ms", "p99_ms", "max_ms"):
        print(f"| {key} | {fmt(pl.get(key))} | {fmt(cl.get(key))} |")
    print(f"| total_cpu_pct | {fmt(pc['total_cpu_pct'], 2)} | "
          f"{fmt(cc['total_cpu_pct'], 2)} |")
    print(f"| per_follower_cpu_pct | {fmt(pc['per_follower_cpu_pct'], 2)} | "
          f"{fmt(cc['per_follower_cpu_pct'], 2)} |")
    print()
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
