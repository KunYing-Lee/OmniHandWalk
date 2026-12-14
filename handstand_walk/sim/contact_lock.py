"""Verify the active MuJoCo Warp kernels without importing Warp or initializing CUDA."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path

LOCK = Path(__file__).with_name("mujoco-warp.lock.json")


def check_install(*, lock_path=LOCK, apply=False):
    lock = json.loads(lock_path.read_text())
    spec = find_spec("mujoco_warp")
    origin = Path(spec.origin).resolve() if spec and spec.origin else None
    package = origin.parent if origin else None
    try:
        dist = distribution("mujoco-warp")
    except PackageNotFoundError:
        dist = None
    problem = None
    if dist is None:
        problem = "mujoco-warp distribution is not installed"
    elif dist.version != lock["version"]:
        problem = f"expected mujoco-warp {lock['version']}, found {dist.version}"
    elif origin != Path(dist.locate_file("")).resolve() / "mujoco_warp/__init__.py":
        problem = f"Python resolves mujoco_warp at {package}, outside the installed distribution"

    found = {}
    for name in lock["files"]:
        path = package / Path(name).relative_to("mujoco_warp") if package else None
        try:
            found[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path else "missing"
        except FileNotFoundError:
            found[name] = "missing"
        except OSError as exc:
            found[name] = f"unreadable ({exc.strerror})"
    changes = [name for name, hashes in lock["files"].items() if found[name] != hashes["patched"]]
    if not problem and not changes:
        return {package.parent / name: digest for name, digest in found.items()}
    if problem or not apply or any(found[name] != lock["files"][name]["wheel"] for name in changes):
        details = "\n".join(
            f"  {name}: found {found[name]}, expected {hashes['patched']}"
            for name, hashes in lock["files"].items()
        )
        raise ValueError(
            f"MuJoCo Warp contact lock failed ({problem or 'kernel SHA-256 mismatch'}).\n{details}\n"
            "Run python -m handstand_walk.sim.contact_lock --apply on the pinned wheel."
        )

    # Setup only. Replace private copies to leave uv's hardlinked wheel cache intact.
    site = package.parent
    with tempfile.TemporaryDirectory(dir=site) as tmp:
        stage = Path(tmp)
        for name in changes:
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(site / name, stage / name)
        subprocess.run(
            [
                "git",
                "apply",
                "--no-index",
                *(f"--include={name}" for name in changes),
                lock_path.parent / lock["patch"],
            ],
            cwd=stage,
            check=True,
            env={**os.environ, "GIT_CEILING_DIRECTORIES": str(site)},
        )
        for name in changes:
            if hashlib.sha256((stage / name).read_bytes()).hexdigest() != lock["files"][name]["patched"]:
                raise ValueError(f"Patch produced unexpected patched bytes for {name}")
        for name in changes:
            os.replace(stage / name, site / name)
    return check_install(lock_path=lock_path)


def checked_simulation_launcher():
    """Only physics workers acquire the Isaac Lab launcher, including on CPU devices."""
    check_install()
    from isaaclab.app import launch_simulation

    return launch_simulation


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    check_install(apply=parser.parse_args().apply)
