"""Native FAST.Farm transport and validated power accounting, reused from the dynamic harness."""

from contextlib import contextmanager
import os
from pathlib import Path
import sys
import time

import numpy as np

from baseline import ROOT

DT = 3.0


@contextmanager
def exclusive_lock(path):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def executable(prefix):
    return prefix / "bin" / ("FAST.Farm.exe" if os.name == "nt" else "FAST.Farm")


def native_environment(prefix, threads):
    env = os.environ.copy()
    env["PATH"] = str(prefix / "bin") + os.pathsep + env["PATH"]
    if os.name == "nt":
        mpi_bin = Path(sys.prefix) / "Library/bin"
        env["PATH"] = os.pathsep.join((str(mpi_bin), env["PATH"]))
        env.setdefault("MPI4PY_LIBMPI", str(mpi_bin / "impi.dll"))
        env.setdefault("I_MPI_FABRICS", "shm:ofi")
        env.setdefault("FI_PROVIDER", "tcp")
    else:
        env["MPI4PY_LIBMPI"] = str(prefix / "lib/libmpi.dylib")
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_DYNAMIC"] = "FALSE"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
    env["XDG_CACHE_HOME"] = str(ROOT / ".cache")
    return env


def read_native_output(filename):
    lines = Path(filename).read_text().splitlines()
    header = next(i for i, line in enumerate(lines) if line.split()[:1] == ["Time"])
    columns = lines[header].split()
    units = lines[header + 1].split()
    data = np.loadtxt(lines[header + 2:])
    if data.ndim != 2 or not np.isfinite(data).all():
        raise ValueError(f"Invalid native output: {filename}")
    return {name: data[:, i] for i, name in enumerate(columns)}, dict(zip(columns, units))


def wait_for_native_outputs(simulator, end_time, timeout=60.0, num_turbines=3):
    """The last MPI exchange precedes the final turbine output-file flush."""
    deadline = time.monotonic() + timeout
    paths = [simulator / f"FarmInputs/Case.T{i+1}.out" for i in range(num_turbines)]
    while True:
        ready = True
        for path in paths:
            try:
                with path.open("rb") as handle:
                    handle.seek(max(0, path.stat().st_size - 4096))
                    tail = handle.read()
                # Require a complete final row, not just its timestamp prefix.
                if not tail.endswith(b"\n"):
                    ready = False
                    break
                last_time = float(tail.splitlines()[-1].split()[0])
                if abs(last_time - end_time) > 1e-7:
                    ready = False
                    break
            except (OSError, ValueError, IndexError):
                ready = False
                break
        if ready:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Native output files did not reach {end_time} seconds: {simulator}")
        time.sleep(0.1)


def physical_metrics(simulator, warmup, duration, trajectory):
    """Integrate high-resolution native kW and check the independent MPI W channel."""
    wait_for_native_outputs(simulator, warmup + duration)
    frames = [read_native_output(simulator / f"FarmInputs/Case.T{i+1}.out") for i in range(3)]
    times = frames[0][0]["Time"]
    powers, yaws, rates = [], [], []
    mpi_powers = np.array([[row[f"turbine_{i+1}_power_mw"] for i in range(3)] for row in trajectory])
    sample_times = np.array([row["native_time_s"] for row in trajectory])
    unit_errors, startup_errors, mpi_lags = [], [], []
    from openfast_toolbox.io.fast_input_file import FASTInputFile
    turbine_dt = float(FASTInputFile(str(simulator / "FarmInputs/FFTest_WT1.fst"))["DT"])
    for i, (frame, units) in enumerate(frames):
        np.testing.assert_allclose(frame["Time"], times, atol=1e-8)
        assert units["GenPwr"] == "(kW)" and units["YawPzn"] == "(deg)"
        powers.append(frame["GenPwr"] / 1000.0)
        yaws.append(frame["YawPzn"])
        rates.append(frame["YawVzn"])
        scored_samples = sample_times >= warmup - 1e-7
        # The MPI exchange can report a measurement one turbine step before the disk sample.
        # Preserve the exact energy times and audit MPI alignment independently.
        for lag in (0.0, turbine_dt):
            expected = np.interp(sample_times - lag, times, powers[-1])
            if np.allclose(mpi_powers[scored_samples, i], expected[scored_samples], rtol=2e-4, atol=2e-5):
                break
        else:
            np.testing.assert_allclose(mpi_powers[scored_samples, i], expected[scored_samples],
                                       rtol=2e-4, atol=2e-5, err_msg=f"Turbine {i+1} native and MPI power disagree")
        mpi_lags.append(lag)
        unit_errors.append(float(np.max(np.abs(mpi_powers[scored_samples, i] - expected[scored_samples]))))
        startup_errors.append(float(np.max(np.abs(mpi_powers[:, i] - expected))))
    powers, yaws, rates = np.array(powers).T, np.array(yaws).T, np.array(rates).T
    mask = (times >= warmup - 1e-7) & (times <= warmup + duration + 1e-7)
    t, p, y, r = times[mask], powers[mask], yaws[mask], rates[mask]
    np.testing.assert_allclose([t[0], t[-1]], [warmup, warmup + duration], atol=1e-7)
    if np.any(p < -1e-6) or np.any(p > 5.1):
        raise ValueError("Scored power is outside the expected nonnegative 5 MW reference-turbine range")
    energy = float(np.trapz(p.sum(axis=1), t) / 3600)
    return {"energy_mwh": energy, "mean_farm_power_mw": energy * 3600 / duration,
            "mean_turbine_power_mw": (np.trapz(p, t, axis=0) / duration).tolist(),
            "min_turbine_power_mw": p.min(axis=0).tolist(),
            "max_turbine_power_mw": p.max(axis=0).tolist(),
            "actual_yaw_travel_deg": np.abs(np.diff(y, axis=0)).sum(axis=0).tolist(),
            "max_abs_actual_yaw_deg": float(np.abs(y).max()),
            "max_abs_measured_yaw_rate_deg_s": float(np.abs(r).max()),
            "measured_rate_samples_above_0_31_deg_s": int((np.abs(r) > 0.31).sum()),
            "measured_rate_samples_above_0_3_deg_s": int((np.abs(r) > 0.3 + 1e-8).sum()),
            "measured_heading_samples_above_25_1_deg": int((np.abs(y) > 25.1).sum()),
            "mpi_measurement_alignment_seconds": mpi_lags,
            "native_output_interval_seconds": float(np.median(np.diff(t))),
            "native_vs_mpi_power_max_abs_error_mw": max(unit_errors),
            "native_vs_mpi_power_all_time_max_abs_error_mw": max(startup_errors),
            "energy_integration": "trapezoid of native 0.1-second GenPwr samples, kW to MW, excluding warmup"}


def prepare_case(output, total_frames, wind_file, layout=None):
    from openfast_toolbox.io.fast_input_file import FASTInputFile
    from wfcrl.environments.data_cases import FastFarmCase
    from wfcrl import simul_utils
    simul_utils.SERVO_DIR = str(ROOT / "external/fastfarm-controllers") + "/"
    x, y = layout if layout is not None else ([0, 504, 1008], [0, 0, 0])
    case = FastFarmCase(num_turbines=len(x), xcoords=x, ycoords=y,
                        dt=3, buffer_window=3, t_init=0, max_iter=total_frames,
                        set_wind_speed=True, set_wind_direction=True)
    simulator = output / "simulator"
    filename = Path(simul_utils.create_ff_case(case.dict(), output_dir=str(simulator)))
    inflow_path = filename.parent / "InflowWind.dat"
    inflow = FASTInputFile(str(inflow_path))
    inflow["WindType"] = 2
    inflow["Filename_Uni"] = '"direction.wnd"'
    inflow.write(str(inflow_path))
    (filename.parent / "direction.wnd").write_bytes(wind_file.read_bytes())
    farm = FASTInputFile(str(filename))
    farm["OutFmt"] = '"ES20.12E3"'
    farm.write(str(filename))
    for row in farm["WindTurbines"]:
        fst_path = filename.parent / str(row[3]).strip('"')
        fst = FASTInputFile(str(fst_path))
        fst["TMax"] = total_frames * DT
        fst["DT_Out"] = 0.1
        fst["OutFmt"] = '"ES20.12E3"'
        fst.write(str(fst_path))
    return filename, simulator
