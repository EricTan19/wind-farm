"""Build the two native MPI controllers from the pinned WFCRL Fortran sources."""

import hashlib
import json
import os
from pathlib import Path
import subprocess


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


def main():
    compiler = RUNTIME / "bin/mpifort"
    if not compiler.is_file():
        raise SystemExit("Install the FAST.Farm runtime and run this script as shown in the README.")
    env = os.environ.copy()
    env["PATH"] = str(compiler.parent) + os.pathsep + env["PATH"]
    manifest = {"compiler": subprocess.check_output([compiler, "--version"], env=env, text=True).splitlines()[0],
                "openfast_sha256": sha256(RUNTIME / "bin/FAST.Farm")}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, (library_name, upstream_sha, replacements) in CONTROLLERS.items():
        upstream = UPSTREAM / name / f"{name}.F90"
        if sha256(upstream) != upstream_sha:
            raise SystemExit(f"Unexpected WFCRL controller source: {upstream}. Check the pinned revision.")
        source = upstream.read_text()
        for before, after in replacements:
            if source.count(before) != 1:
                raise SystemExit(f"Controller patch does not match {upstream}")
            source = source.replace(before, after, 1)
        generated, library = OUTPUT / upstream.name, OUTPUT / library_name
        generated.write_text(source)
        args = [*FLAGS, str(generated.relative_to(ROOT)), "-o", str(library.relative_to(ROOT))]
        subprocess.run([compiler, *args], cwd=ROOT, env=env, check=True)
        manifest[name] = {"upstream_sha256": upstream_sha, "source_sha256": sha256(generated),
                          "library_sha256": sha256(library),
                          "build_command": [str(compiler.relative_to(ROOT)), *args]}
    (OUTPUT / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Built both controller libraries in {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
