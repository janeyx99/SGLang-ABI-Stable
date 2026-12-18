"""Check CUDA wheel metadata and every native library without importing the wheel."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import asdict
from email.parser import BytesParser
from pathlib import Path

from packaging.requirements import Requirement
from packaging.tags import parse_tag
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

TORCH_FLOOR = Version("2.11")


def check_metadata(archive, wheel, *, pypi):
    name, version, _, tags = parse_wheel_filename(wheel.name)
    if version.local != (None if pypi else "cu134"):
        raise RuntimeError(f"Unexpected CUDA local version: {wheel.name}")

    def read_metadata(filename):
        (path,) = [
            n for n in archive.namelist() if n.endswith(f".dist-info/{filename}")
        ]
        return BytesParser().parsebytes(archive.read(path))

    wheel_tags = read_metadata("WHEEL").get_all("Tag", [])
    if tags != set().union(*map(parse_tag, wheel_tags)) or any(
        tag.abi != "abi3" for tag in tags
    ):
        raise RuntimeError(f"Expected matching abi3 tags: {wheel.name}, {wheel_tags}")
    metadata = read_metadata("METADATA")
    if (
        canonicalize_name(metadata["Name"]) != name
        or Version(metadata["Version"]) != version
    ):
        raise RuntimeError(f"Inconsistent METADATA: {wheel.name}")
    torch = [
        req
        for req in map(Requirement, metadata.get_all("Requires-Dist", []))
        if canonicalize_name(req.name) == "torch"
    ]
    if torch == [Requirement(f"torch>={TORCH_FLOOR}")]:
        return TORCH_FLOOR
    raise RuntimeError(
        f"Expected a stable Torch lower bound in {wheel.name}, got {torch}"
    )


def inspect_library(library, floor):
    from torch_abi_audit import cpython_abi, torch_abi
    from torch_abi_audit.demangle import demangle_symbol

    # torch-abi-audit 0.2.0 uses nm -j (unsupported on older binutils) and
    # silently treats nm failures as an empty symbol table. Use POSIX output
    # and check the exit code before applying its symbol classifiers.
    result = subprocess.run(["nm", "-DuP", library], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Cannot inspect {library.name}: {result.stderr}")
    symbols = [
        demangle_symbol(line.split()[0])
        for line in result.stdout.splitlines()
        if line.strip()
    ]
    torch = torch_abi.classify_symbols(symbols)
    cpython = cpython_abi.classify_symbols(symbols, library.name)
    # Dispatcher libraries have no Python symbols. Check violations rather
    # than requiring a positive CPython verdict for those libraries.
    if (
        cpython.violations
        or torch.unknown_shim_symbols
        or (library.name.endswith(".abi3.so") and not torch.stable_shim_count)
        or (
            torch.uses_torch
            and (
                not torch.stable
                or not torch.min_torch_version
                or Version(torch.min_torch_version) > floor
            )
        )
    ):
        raise RuntimeError(
            f"{library.name} failed ABI audit for torch {floor}: {torch}, {cpython}"
        )
    return {"torch": asdict(torch), "cpython": asdict(cpython)}


def audit_wheel(wheel, *, pypi=False):
    wheel = Path(wheel)
    reports = {}
    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory() as directory:
        floor = check_metadata(archive, wheel, pypi=pypi)
        for member in archive.infolist():
            if not re.search(r"\.so(?:\.\d+)*$", member.filename):
                continue
            # Never extract archive paths. Inspect versioned SONAMEs and bundled
            # libraries too, not just modules with a PyInit entry point.
            library = Path(directory) / Path(member.filename).name
            with archive.open(member) as src, library.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            reports[member.filename] = inspect_library(library, floor)
            library.unlink()
    if not any(r["torch"]["stable_shim_count"] for r in reports.values()):
        raise RuntimeError(f"No native Torch libraries found in {wheel}")
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pypi", action="store_true", help="Require stripped versions")
    parser.add_argument("wheels", nargs="+", type=Path)
    args = parser.parse_args()
    for wheel in args.wheels:
        print(json.dumps({wheel.name: audit_wheel(wheel, pypi=args.pypi)}, indent=2))


if __name__ == "__main__":
    main()
