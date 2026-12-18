"""Build and audit cu134 wheels locally; never publish or fetch a companion PR.

Default: build sglang-kernel only. Pass --fa3-source /path/to/sgl-flash-attn
to include a trusted local FA3 checkout, including uncommitted changes.
Builds run their code in disposable copies, not in the original checkouts.

--plan needs Python 3.11+ and packaging. Builds also need a native Linux host,
Docker with buildx, git, binutils and torch-abi-audit==0.2.0.
"""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
import tomllib
from importlib.metadata import version
from pathlib import Path

from audit_cuda_wheels import TORCH_FLOOR, audit_wheel
from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
CUDA = "13.4"


def build_plan(args):
    project = tomllib.loads((ROOT / "python/pyproject.toml").read_text())["project"]
    requirements = {r.name: r for r in map(Requirement, project["dependencies"])}
    sources = {"sglang-kernel": ROOT / "python/sglang/kernels/aot"}
    if args.fa3_source:
        sources["sgl-fa3"] = args.fa3_source.resolve()
    packages = {}
    for name, source in sources.items():
        req = requirements[name]
        if req.marker and not req.marker.evaluate(
            {"sys_platform": "linux", "platform_machine": args.arch}
        ):
            raise ValueError(f"{name} is not supported on {args.arch}")
        (pin,) = req.specifier
        if pin.operator != "==":
            raise ValueError(f"Expected a version pin for {name}: {req}")
        packages[name] = {
            "source": str(source),
            "version": str(Version(pin.version)),
            "python": "3.11" if name == "sglang-kernel" else "3.12",
        }
    return {
        "architecture": args.arch,
        "cuda": CUDA,
        "build_torch": "2.15.0+cu134",
        "target_torch": str(TORCH_FLOOR),
        "packages": packages,
    }


def build_package(name, package, arch, work):
    source = Path(package["source"])
    if work.is_relative_to(source):
        raise ValueError(f"Work directory must be outside {source}")
    # Never reuse native artifacts or overwrite a developer's version files.
    tree = shutil.copytree(
        source,
        work / name,
        ignore=shutil.ignore_patterns(
            ".git",
            ".venv",
            "agent_space",
            "build",
            "dist",
            "dist-pypi",
            "__pycache__",
            "*.so",
            "*.so.*",
            "*.egg-info",
        ),
    )
    version = package["version"]
    python = package["python"]
    if name == "sgl-fa3":
        tree = tree / "sgl_fa3"
        (tree / "python/sgl_fa3/_version.py").write_text(f'__version__ = "{version}"\n')
        command = ["scripts/build.sh", python, CUDA, ROOT]
    else:
        command = ["./build.sh", python, CUDA, arch]
    subprocess.run(["bash", *command], cwd=tree, check=True)
    (wheel,) = (tree / "dist").glob("*.whl")
    dist, built, _, tags = parse_wheel_filename(wheel.name)
    if (
        dist != name
        or built.public != version
        or not all(t.platform.endswith(f"_{arch}") for t in tags)
    ):
        raise RuntimeError(f"Unexpected {name} wheel for {arch}: {wheel.name}")
    return wheel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", action="store_true", help="Print inputs without building"
    )
    parser.add_argument(
        "--arch", choices=["x86_64", "aarch64"], default=platform.machine()
    )
    parser.add_argument(
        "--fa3-source",
        type=Path,
        help="Trusted local sgl-flash-attn root (x86_64 only)",
    )
    parser.add_argument(
        "--work-dir", type=Path, help="Empty directory for build copies"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist/abi-cu134")
    args = parser.parse_args()
    plan = build_plan(args)
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    if platform.machine() != args.arch or platform.system() != "Linux":
        parser.error("Build on a native Linux host of the selected architecture")
    if version("torch-abi-audit") != "0.2.0":
        parser.error("Install torch-abi-audit==0.2.0 to inspect minimum shim versions")
    for command in ("docker", "git", "nm"):
        if shutil.which(command) is None:
            parser.error(f"Required executable is missing: {command}")
    work = (args.work_dir or Path(tempfile.mkdtemp(prefix="sglang-abi-"))).resolve()
    output = args.output_dir.resolve()
    for directory in (work, output):
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            parser.error(f"Use an empty directory: {directory}")
    for name, package in plan["packages"].items():
        source = package["source"]
        package["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=source, text=True
        ).strip()
        package["modified_files"] = subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain", "--", "."],
            cwd=source,
            text=True,
        ).splitlines()
        wheel = build_package(name, package, args.arch, work)
        package["audit"] = audit_wheel(wheel)
        package["wheel"] = wheel.name
        with wheel.open("rb") as fp:
            package["sha256"] = hashlib.file_digest(fp, "sha256").hexdigest()
        shutil.copy2(wheel, output)
    (output / "build-manifest.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Audited CUDA wheels and build-manifest.json: {output}")


if __name__ == "__main__":
    main()
