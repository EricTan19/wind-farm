"""Build the two native MPI controllers from the pinned WFCRL Fortran sources."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "external/fastfarm-runtime"
UPSTREAM = ROOT / "external/wfcrl-env/wfcrl/simulators/fastfarm/src"
OUTPUT = ROOT / "external/fastfarm-controllers"
FLAGS = ("-shared", "-fPIC", "-cpp", "-DIMPLICIT_DLLEXPORT", "-ffree-line-length-none",
         "-fdefault-real-8", "-fallow-argument-mismatch", "-O2")

CONTROLLERS = {
    "DISCON": (
        "DISCON_WT1.dll",
        "ee13cafa2c07d5063b6e67bdbddf0ba722cd9772a8c339a329bbf28db18ef675",
        (
            ("avrSWAP(48) = 1*(YawRef - YawAngle)!yaw rate",
             "avrSWAP(48) = MIN(MAX(YawRef - YawAngle, -0.00523598776), 0.00523598776) ! 0.3 deg/s"),
        ),
    ),
    "SC_DLL": (
        "SC_DLL.dll",
        "117f7a21b817462ee4a0f3151e65fb6b5b296c52bf6f663b39debe376fb90a5f",
        (
            ("   if (int(t)==0) then\n      print *, 'Initialize MPI'",
             "   if (int(t)==0) then\n      yawRef = 0.0\n      pitchRef = 0.0\n"
             "      torqueRef = 0.0\n      print *, 'Initialize MPI'"),
            ("from_SCglob(1) = 0.005235 !0.3deg/s",
             "! No global output: NumSC2CtrlGlob is zero; yaw rate is limited in DISCON."),
        ),
    ),
}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def windows_runtime():
    original = RUNTIME / "bin/FAST.Farm-original.exe"
    if sha256(original) != "ef236a522df90687ec60ae0112374767d00768d21e4de6910818396649a1565d":
        raise ValueError("Expected the OpenFAST v3.5.3 FAST.Farm_x64.exe release executable")
    content = bytearray(original.read_bytes())
    header = struct.unpack_from("<I", content, 0x3C)[0]
    if content[header:header+4] != b"PE\0\0" or struct.unpack_from("<H", content, header+24)[0] != 0x20B:
        raise ValueError("Expected a 64-bit Windows executable")
    # The published binary's stack overflows when initializing the larger Ablaincourt wind grid.
    reserve = 256 * 1024 * 1024
    struct.pack_into("<Q", content, header + 24 + 72, reserve)
    executable = RUNTIME / "bin/FAST.Farm.exe"
    executable.write_bytes(content)
    return executable, {"original_openfast_sha256": sha256(original), "stack_reserve_bytes": reserve}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gfortran", type=Path, default=ROOT / "external/mingw64/bin/gfortran.exe")
    args = parser.parse_args()
    windows = os.name == "nt"
    compiler = args.gfortran.resolve() if windows else RUNTIME / "bin/mpifort"
    if not compiler.is_file():
        raise SystemExit("Install the FAST.Farm runtime and run this script as shown in the README.")
    env = os.environ.copy()
    env["PATH"] = str(compiler.parent) + os.pathsep + env["PATH"]
    executable, details = windows_runtime() if windows else (RUNTIME / "bin/FAST.Farm", {})
    manifest = {**details,
                "compiler": subprocess.check_output([compiler, "--version"], env=env, text=True).splitlines()[0],
                "openfast_sha256": sha256(executable)}
    if windows:
        mpi = Path(sys.prefix) / "Library"
        manifest["mpi_sha256"] = sha256(mpi / "bin/impi.dll")
        for library in ("libquadmath-0.dll", "libwinpthread-1.dll", "libgcc_s_seh-1.dll"):
            shutil.copy2(compiler.parent / library, executable.parent / library)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, (library_name, upstream_sha, replacements) in CONTROLLERS.items():
        upstream = UPSTREAM / name / f"{name}.F90"
        source = upstream.read_text()
        if hashlib.sha256(source.encode()).hexdigest() != upstream_sha:
            raise SystemExit(f"Unexpected WFCRL controller source: {upstream}. Check the pinned revision.")
        for before, after in replacements:
            if source.count(before) != 1:
                raise SystemExit(f"Controller patch does not match {upstream}")
            source = source.replace(before, after, 1)
        generated, library = OUTPUT / upstream.name, OUTPUT / library_name
        generated.write_text(source)
        options = [*FLAGS, str(generated.relative_to(ROOT)), "-o", str(library.relative_to(ROOT))]
        if windows:
            options.extend(("-static-libgfortran", "-static-libgcc"))
        if windows and name == "SC_DLL":
            # MinGW appends an underscore to Fortran symbols, while Intel MPI exports uppercase names.
            routines = sorted({name.upper() for name in re.findall(r"^\s*call (mpi_\w+)", source, re.I | re.M)})
            aliases = OUTPUT / "mpi_aliases.s"
            aliases.write_text(".text\n" + "".join(
                f".globl {routine.lower()}_\n{routine.lower()}_:\n  jmp *__imp_{routine}(%rip)\n"
                for routine in routines))
            options.extend((str(aliases.relative_to(ROOT)), f"-I{mpi / 'include'}", str(mpi / "lib/impi.lib")))
        subprocess.run([compiler, *options], cwd=ROOT, env=env, check=True)
        compiler_path = str(compiler) if windows else str(compiler.relative_to(ROOT))
        manifest[name] = {"upstream_sha256": upstream_sha, "source_sha256": sha256(generated),
                          "library_sha256": sha256(library),
                          "build_command": [compiler_path, *options]}
    (OUTPUT / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Built both controller libraries in {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
