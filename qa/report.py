import argparse
import csv

import numpy as np

SETTLE_S = 1.0  # skip the transient after each command change
FALL_HEIGHT_M = 0.5  # well below the ~0.74 m walking height
WARMUP_ROWS = 10  # first inferences include one-off setup cost


def load_columns(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}


def find_segments(c):
    changed = (np.diff(c["cmd_vx_mps"]) != 0) | (np.diff(c["cmd_yaw_radps"]) != 0)
    edges = [0, *(np.flatnonzero(changed) + 1).tolist(), len(changed) + 1]
    return list(zip(edges[:-1], edges[1:]))


def segment_stats(c, segment, settle_s):
    start, end = segment
    start += round(settle_s / (c["t_s"][1] - c["t_s"][0]))
    if start >= end:
        return None  # too short to settle, e.g. the log stopped at a fall
    cmd_vx, cmd_yaw = c["cmd_vx_mps"][start], c["cmd_yaw_radps"][start]
    vx, yaw = c["vx_mps"][start:end], c["yaw_rate_radps"][start:end]
    return {
        "cmd_vx": cmd_vx,
        "mean_vx": vx.mean(),
        "mae_vx": np.abs(vx - cmd_vx).mean(),
        "cmd_yaw": cmd_yaw,
        "mean_yaw": yaw.mean(),
        "mae_yaw": np.abs(yaw - cmd_yaw).mean(),
        "min_height": c["height_m"][start:end].min(),
    }


def run_summary(c):
    t = c["t_s"]
    below = np.flatnonzero(c["height_m"] < FALL_HEIGHT_M)
    p50, p99 = np.percentile(c["infer_ms"][WARMUP_ROWS:], [50, 99])
    return {
        "fall": len(below) > 0,
        "survival_s": t[below[0]] if len(below) else t[-1] + t[1] - t[0],
        "infer_p50_ms": p50,
        "infer_p99_ms": p99,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    c = load_columns(parser.parse_args().csv_path)

    for name, value in run_summary(c).items():
        print(f"{name}: {value if name == 'fall' else format(value, '.3f')}")
    for segment in find_segments(c):
        stats = segment_stats(c, segment, SETTLE_S)
        print(segment, "too short" if stats is None else "  ".join(f"{k}={v:.3f}" for k, v in stats.items()))


if __name__ == "__main__":
    main()
