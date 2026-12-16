"""WEDA-FALL native-rate inventory and movement windows."""
import csv
import hashlib
import re
from pathlib import Path
import numpy as np

ROOT = Path("data/raw/WEDA-FALL-main/dataset")
YOUNG = set(range(1, 15))
ELDER = set(range(21, 32))
DAILY = {f"D{i:02}" for i in range(1, 12)}
FALLS = {f"F{i:02}" for i in range(1, 9)}
FEATURES = ["acc_min", "acc_max", "acc_std", "acc_diff_rms",
            "gyro_mean", "gyro_max", "gyro_std", "gyro_diff_rms"]


def activities(user):
    if user in YOUNG:
        return DAILY | FALLS
    if user in ELDER:
        return {"D01", "D04", "D09", "D10", "D11"} | (
            set() if user in {21, 22, 25} else {"D03"})
    raise ValueError(f"Unknown user {user}")


def read_sensor(path, kind):
    with path.open(encoding="utf-8-sig") as stream:
        if stream.readline().strip().split(",") != [
                f"{kind}_{axis}_list" for axis in ("time", "x", "y", "z")]:
            raise ValueError(f"Bad header {path}")
        x = np.loadtxt(stream, delimiter=",", ndmin=2)
    if x.shape[1] != 4 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError(f"Invalid samples {path}")
    t = x[:, 0]
    if t[0] != 0 or t.min() < -0.5 or t.max() <= 0:
        raise ValueError(f"Invalid clock {path}")
    rate = (len(t) - 1) / t.max()
    v = np.linalg.norm(x[:, 1:], axis=1)
    # Scale plausibility only. CSV headers have no physical unit metadata.
    if not 38 <= rate <= 53 or not 0 < v.max() <= (100 if kind == "accel" else 45):
        raise ValueError(f"Check scale or sampling rate {path}")
    if kind == "accel" and not 6 <= np.median(v) <= 16:
        raise ValueError(f"Expected acceleration including gravity in m/s^2 {path}")
    dt = np.diff(t)
    stats = dict(min_time=t.min(), hz=rate, seconds=t.max(), reversals=int(sum(dt <= 0)),
                 max_gap=dt.max(), median_dt=np.median(dt), median_norm=np.median(v),
                 peak=v.max(), samples=len(v))
    return x[:, 1:], {kind + "_" + k: val for k, val in stats.items()}


def features(a, g):
    """Rows of 100 magnitude samples, SI units."""
    def delta(v):
        return np.sqrt(np.mean(np.diff(v, axis=1)**2, axis=1))
    return np.column_stack((a.min(1), a.max(1), a.std(1), delta(a),
                            g.mean(1), g.max(1), g.std(1), delta(g))).astype("f4")


def windows(streams, duration):
    # Preserve file order despite receipt-time batching. Align on common support.
    clock = np.arange(int(np.floor(duration * 50)) + 1) / 50
    blocks = []
    for xyz, seconds in streams:
        grid = np.linspace(0, seconds, len(xyz))
        axes = np.column_stack([np.interp(clock, grid, axis) for axis in xyz.T])
        norm = np.linalg.norm(axes, axis=1)
        blocks.append(np.lib.stride_tricks.sliding_window_view(norm, 100)[::25])
    return features(*blocks), clock[99::25]


def load(root=ROOT):
    with (root / "fall_timestamps.csv").open(encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        if next(reader) != ["filename", "start_time", "end_time"]:
            raise ValueError("Invalid annotation schema")
        events = {}
        for key, start, end in reader:
            if key in events:
                raise ValueError(f"Duplicate annotation {key}")
            events[key] = float(start), float(end)
    pairs = {}
    vertical = set()
    for path in sorted((root / "50Hz").glob("*/*.csv")):
        match = re.fullmatch(r"(U(\d{2})_R(\d{2}))_(accel|gyro|orientation|vertical_accel)\.csv", path.name)
        if not match:
            raise ValueError(f"Invalid filename {path}")
        stem, uid, rep, kind = match.groups()
        act = path.parent.name
        u, r = int(uid), int(rep)
        if act not in activities(u) or r < 1 or (u in YOUNG and r > (4 if act == "F08" else 3)):
            raise ValueError(f"Invalid trial {path}")
        key = act + "/" + stem
        pairs.setdefault(key, (u, act, r, {}))[3][kind] = path
        if kind == "vertical_accel":
            vertical.add(key)
    expected = {(u, act) for u in YOUNG | ELDER for act in activities(u)}
    missing = expected - {(u, act) for u, act, _, _ in pairs.values()}
    required = {f"{act}/U{u:02}_R{r:02}" for u in YOUNG for act in activities(u)
                for r in range(1, 5 if act == "F08" else 4)}
    if required - pairs.keys():
        raise ValueError(f"Missing trials {sorted(required - pairs.keys())}")
    if missing or len(pairs) != 969 or len(events) != 350:
        raise ValueError(f"Found {len(pairs)}/969 trials, {len(events)}/350 annotations, missing user/activity {missing}")
    rows, arrays, times, seen = [], [], [], set()
    for key, (u, act, r, files) in pairs.items():
        if not {"accel", "gyro"} <= files.keys():
            raise ValueError(f"Incomplete sensor pair {key}")
        row = dict(key=key, user=u, activity=act, rep=r, fall=act in FALLS,
                   vertical=key in vertical, orientation="orientation" in files)
        streams = []
        for kind in ("accel", "gyro"):
            xyz, stats = read_sensor(files[kind], kind)
            digest = hashlib.sha256(xyz.tobytes()).digest()
            if digest in seen:
                raise ValueError(f"Duplicate sensor data {key}")
            seen.add(digest)
            row.update(stats)
            streams.append((xyz, stats[kind + "_seconds"]))
        seconds = min(s for _, s in streams)
        if (key in events) != row["fall"] or seconds < 2:
            raise ValueError(f"Check duration or annotation {key}")
        start, end = events.get(key, (0, seconds))
        if not 0 <= start < end <= seconds:
            raise ValueError(f"Bad event {key}")
        x, t = windows(streams, seconds)
        if not ((t >= start) & (t <= end)).any():
            raise ValueError(f"No eligible window {key}")
        row.update(start=start, end=end, windows=len(t))
        rows.append(row)
        arrays.append(x)
        times.append(t)
    return rows, arrays, times
