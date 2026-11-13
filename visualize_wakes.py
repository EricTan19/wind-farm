"""Export real FLORIS wake fields for a small, interactive yaw sweep."""

import base64
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))

import numpy as np
from floris.tools import FlorisInterface


def main():
    config = ROOT / "results/ablaincourt_zero_yaw/floris.yaml"
    baseline = json.loads((config.parent / "summary.json").read_text())
    nx, ny, vmax = 160, 72, 9.0
    output = {"source": "FLORIS 3.5, baseline floris.yaml", "wind_speed": 8,
              "wind_direction": 270, "height": 90, "nx": nx, "ny": ny,
              "velocity_encoding": "base64 uint8, rows ascending y, columns ascending x",
              "velocity_max": vmax, "layouts": {}}
    for name in ["Ablaincourt", "Three turbines"]:
        fi = FlorisInterface(str(config))
        if name == "Three turbines":
            fi.reinitialize(layout_x=[0, 504, 1008], layout_y=[0, 0, 0])
            bounds = [-200, 1750, -460, 460]
        else:
            bounds = [200, 3050, -650, 700]
        positions = np.column_stack([fi.layout_x, fi.layout_y]).tolist()
        cases = []
        for yaw in range(-30, 31, 5):
            angles = np.zeros((1, 1, len(positions)))
            angles[0, 0, 0] = yaw
            fi.calculate_wake(yaw_angles=angles)
            powers = fi.get_turbine_powers().reshape(-1) / 1e6
            plane = fi.calculate_horizontal_plane(
                height=90, x_resolution=nx, y_resolution=ny,
                x_bounds=bounds[:2], y_bounds=bounds[2:], yaw_angles=angles)
            grid = plane.df.pivot(index="x2", columns="x1", values="u").to_numpy()
            if grid.shape != (ny, nx) or not np.isfinite(grid).all():
                raise RuntimeError("Invalid velocity plane")
            encoded = np.rint(np.clip(grid / vmax, 0, 1) * 255).astype(np.uint8)
            cases.append({"yaw": yaw, "power_mw": np.round(powers, 6).tolist(),
                          "velocity": base64.b64encode(encoded.tobytes()).decode()})
        zero = next(case for case in cases if case["yaw"] == 0)
        if name == "Ablaincourt":
            np.testing.assert_allclose(zero["power_mw"], baseline["mean_turbine_power_mw"],
                                       atol=5.1e-7, rtol=0)
        output["layouts"][name] = {"positions": positions, "bounds": bounds,
                                    "diameter": 126, "cases": cases}
        best = max(cases, key=lambda case: sum(case["power_mw"]))
        print(f"{name}: baseline {sum(zero['power_mw']):.6f} MW; "
              f"best in T1 sweep {best['yaw']} deg, {sum(best['power_mw']):.6f} MW")
    destination = ROOT / "results/wake_data.json"
    destination.write_text(json.dumps(output, separators=(",", ":")))
    print(f"Saved {destination} ({destination.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
