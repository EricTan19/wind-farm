"""Shared wind cases, actuator constraints and FLORIS reward for the IPPO comparison."""

import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from baseline import ROOT

OUT = ROOT / "results/counterfactual_ippo"
DATA = ROOT / "external/wfcrl-benchmark/data/smarteole.csv"
CONFIG = ROOT / "results/ablaincourt_zero_yaw/floris.yaml"
PREFIX = ROOT / "external/fastfarm-runtime"
LAYOUT = (0, 504, 1008)
CENTER = 270.0
INTERVAL = 60
MINUTES = 30
WARMUP = 300
SAMPLES = 3
SPEED_LIMITS = (5.0, 13.0)
DIRECTION_LIMITS = (255.0, 285.0)
HEADING_LIMIT = 25.0
YAW_RATE = 0.3
TRAVEL_PER_SECOND = 0.03
INCREMENT_LIMIT = 5.0
RAMP_WEIGHTS = np.array([6.0, 6.0, 6.0, 42.0])
RAMP_TIMES = np.cumsum(RAMP_WEIGHTS) - RAMP_WEIGHTS / 2
REGIMES = ("crosses_270", "above_270", "below_270")
ARMS = ("shared_reward", "difference_reward")
BASELINES = ("greedy_alignment", "floris_lookup")
AXES = (np.arange(5.0, 13.1), np.arange(255.0, 285.1, 2.5),
        *(np.arange(-40.0, 40.1, 5.0),) * 3)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def project(heading, travel, action, minute):
    available = np.maximum(0.0, (minute + 1) * INTERVAL * TRAVEL_PER_SECOND - travel)
    limit = np.minimum(INCREMENT_LIMIT, available)
    return np.clip(heading + np.clip(action, -limit, limit), -HEADING_LIMIT, HEADING_LIMIT)


def observations(heading, travel, speed, direction, minute):
    wind = np.broadcast_to(np.asarray(speed)[..., None], heading.shape)
    bearing = np.broadcast_to(wrap(np.asarray(direction) - CENTER)[..., None], heading.shape)
    available = np.maximum(0.0, (minute + 1) * INTERVAL * TRAVEL_PER_SECOND - travel)
    # Each actor sees its own commanded heading and turn allowance plus the common upstream estimate.
    return np.stack((heading / HEADING_LIMIT, (wind - 8) / 5, bearing / 15,
                     np.minimum(available, INCREMENT_LIMIT) / INCREMENT_LIMIT), axis=-1).astype(np.float32)


def wind_groups():
    with DATA.open(newline="") as handle:
        rows = [(datetime.fromisoformat(r["_id"]), float(r["ws"]), (float(r["wd"]) + 60) % 360)
                for r in csv.DictReader(handle)]
    rows.sort()
    groups = {"train": [], "validation": [], "test": []}
    for start in range(len(rows) - SAMPLES + 1):
        values = rows[start:start + SAMPLES]
        first = values[0][0]
        if any(t != first + timedelta(minutes=10 * i) or t.year != first.year
               for i, (t, _, _) in enumerate(values)):
            continue
        samples = np.asarray([r[1:] for r in values])
        speed, direction = samples.T
        if (np.any((speed < SPEED_LIMITS[0]) | (speed > SPEED_LIMITS[1]))
                or np.any((direction < DIRECTION_LIMITS[0]) | (direction > DIRECTION_LIMITS[1]))
                or np.ptp(direction) < 4):
            continue
        regime = ("crosses_270" if direction.min() < CENTER < direction.max() else
                  "above_270" if direction.min() >= CENTER else "below_270")
        group = "train" if first.year < 2018 else "validation" if first.year == 2018 else "test"
        groups[group].append({"start": first.isoformat(), "regime": regime, "samples": samples.tolist()})
    return groups


def select_winds(candidates, count):
    """Take separated chronologically distributed test windows, using wind only."""
    chosen = []
    for regime in REGIMES:
        eligible = [r for r in candidates if r["regime"] == regime]
        if count == 1:  # Native runs use moderate speeds, where wake-steering headroom is plausible.
            eligible = [r for r in eligible if np.all((np.asarray(r["samples"])[:, 0] >= 6)
                                                      & (np.asarray(r["samples"])[:, 0] <= 10))]
        for part in np.array_split(np.arange(len(eligible)), count):
            midpoint = len(part) // 2
            for i in sorted(part, key=lambda k: abs(k - part[midpoint])):
                row = eligible[i]
                t = datetime.fromisoformat(row["start"])
                if all(abs(t - datetime.fromisoformat(r["start"])) >= timedelta(hours=24) for r in chosen):
                    chosen.append(row)
                    break
            else:
                raise ValueError(f"Insufficient separated wind episodes in {regime}")
    return chosen


def ramp_times(samples):
    """Wind is held between records, with a one-minute ramp into the next record."""
    knots = [0.0]
    values = [samples[0]]
    for i in range(1, len(samples)):
        knots.extend([600.0 * i - INTERVAL, 600.0 * i])
        values.extend([samples[i - 1], samples[i]])
    knots.append(MINUTES * INTERVAL)
    values.append(samples[-1])
    return np.asarray(knots), np.asarray(values)


def profile(samples, seconds):
    knots, values = ramp_times(samples)
    return np.stack([np.interp(seconds, knots, values[:, i]) for i in range(2)], axis=-1)


def write_inflow(path, samples):
    times, values = ramp_times(samples)
    full = [(0, *values[0]), *zip(times + WARMUP, *values.T)]
    with path.open("w") as handle:
        handle.write("! Time WindSpeed WindDir VertSpeed HorizShear VertPwrLaw VertLinShear Gust\n")
        for second, speed, direction in full:
            handle.write(f"{second:g} {speed:.9f} {direction - CENTER:.9f} 0 0 0.2 0 0\n")


class FlorisFarm:
    """Direct FLORIS farm power in MW and the WFCRL rotor load proxy."""

    def __init__(self):
        from floris.tools import FlorisInterface

        self.interface = FlorisInterface(str(CONFIG))
        self.interface.reinitialize(layout_x=list(LAYOUT), layout_y=[0, 0, 0], wind_shear=0.2)

    def __call__(self, points):
        shape = points.shape[:-1]
        results = []
        for batch in np.array_split(points.reshape(-1, 5), max(1, (points.size // 5 + 1023) // 1024)):
            self.interface.reinitialize(wind_speeds=batch[:, 0], wind_directions=batch[:, 1], time_series=True)
            self.interface.calculate_wake(yaw_angles=batch[:, None, 2:])
            power = self.interface.get_turbine_powers().reshape(len(batch), 3).sum(axis=1) / 1e6
            flow = self.interface.floris.flow_field
            load = (flow.turbulence_intensity_field.reshape(len(batch), 3)
                    + sum(velocity.std(axis=(-2, -1)).reshape(len(batch), 3)
                          for velocity in (flow.u, flow.v, flow.w))).mean(axis=1) / 4
            results.append(np.column_stack([power, load]))
        combined = np.concatenate(results).reshape(*shape, 2)
        if not np.isfinite(combined).all() or (combined < 0).any():
            raise ValueError("Invalid FLORIS power or load")
        return combined


class FlorisGrid:
    def __init__(self, path):
        self.values = np.load(path, mmap_mode="r")

    def __call__(self, points):
        coords = [(points[..., i] - axis[0]) / (axis[1] - axis[0]) for i, axis in enumerate(AXES)]
        return np.stack([map_coordinates(self.values[..., channel], coords, order=1,
                                        mode="nearest", prefilter=False) for channel in (0, 1)], axis=-1)


def ramp_points(heading, target, wind):
    ramp = heading[..., None, :] + np.clip(target[..., None, :] - heading[..., None, :],
                                          -YAW_RATE * RAMP_TIMES[:, None], YAW_RATE * RAMP_TIMES[:, None])
    yaw = wrap(wind[..., 1, None] - CENTER - ramp)
    return np.concatenate((np.broadcast_to(wind, (*yaw.shape[:-1], 2)), yaw), axis=-1)


def reward_step(solver, heading, target, wind, difference):
    """Evaluate the actual branch and efficient unilateral hold branches without updating state."""
    if difference:
        counterfactual = np.repeat(target[:, None, :], 3, axis=1)
        i = np.arange(3)
        counterfactual[:, i, i] = heading
        commands = np.concatenate((target[:, None], counterfactual), axis=1)
    else:
        commands = target[:, None]
    points = ramp_points(heading[:, None, :], commands, wind[:, None])
    power, load = np.moveaxis(solver(points), -1, 0)
    reward = ((1000 * power / (3 * points[..., 0] ** 3) - load) * RAMP_WEIGHTS).sum(axis=-1) / INTERVAL
    energy = power[:, 0] @ RAMP_WEIGHTS / 3.6
    shared = reward[:, 0]
    return (shared[:, None] - reward[:, 1:] if difference else np.repeat(shared[:, None], 3, axis=1),
            shared, energy, load[:, 0] @ RAMP_WEIGHTS / INTERVAL)


def build_lookup(solver):
    speeds = np.arange(5.0, 13.1, 0.5)
    directions = np.arange(255.0, 285.1)
    nodes = np.stack(np.meshgrid(speeds, directions, indexing="ij"), axis=-1)
    headings = np.arange(-HEADING_LIMIT, HEADING_LIMIT + 0.1, 2.5)
    pairs = np.stack(np.meshgrid(headings, headings, indexing="ij"), axis=-1).reshape(-1, 2)
    goals = np.empty((*nodes.shape[:-1], len(pairs) + 1, 3))
    bearing = nodes[..., 1] - CENTER
    goals[..., 2] = bearing[..., None]
    goals[..., 1:, :2] = pairs
    goals[..., 0, :2] = bearing[..., None]
    yaw = wrap(nodes[..., 1, None, None] - CENTER - goals)
    points = np.concatenate((np.broadcast_to(nodes[..., None, :], (*yaw.shape[:-1], 2)), yaw), axis=-1)
    power = solver(points)[..., 0]
    cost = np.where(power >= power.max(axis=-1, keepdims=True) - 1e-9, np.abs(yaw).sum(axis=-1), np.inf)
    best = cost.argmin(axis=-1)
    offsets = np.take_along_axis(yaw, best[..., None, None], axis=-2).squeeze(-2)
    optimal = np.take_along_axis(power, best[..., None], axis=-1).squeeze(-1)
    return {"speeds": speeds.tolist(), "directions": directions.tolist(), "yaw_offsets": offsets.tolist(),
            "aligned_power_mw": power[..., 0].tolist(), "optimized_power_mw": optimal.tolist()}
