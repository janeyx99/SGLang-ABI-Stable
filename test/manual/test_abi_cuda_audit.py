"""Exercise the release audit on tiny ELF files, without CUDA or torch installed."""

import importlib.util
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

_script = Path(__file__).resolve().parents[2] / "scripts/audit_cuda_wheels.py"
_spec = importlib.util.spec_from_file_location("audit_cuda_wheels", _script)
_audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_audit)


def library(tmp_path, symbol):
    # Leave one undefined reference for torch-abi-audit's symbol inspection.
    path = tmp_path / "test.so"
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", path],
        input=f"extern void {symbol}(void); void test(void) {{ {symbol}(); }}",
        text=True,
        check=True,
    )
    return path.read_bytes()


def wheel(tmp_path, requirement="torch>=2.11", tag="cp311-abi3", **members):
    version = "1.0+cu134"
    dist = f"sglang_kernel-{version}"
    path = tmp_path / f"{dist}-cp311-abi3-linux_x86_64.whl"
    with ZipFile(path, "w") as archive:
        archive.writestr(f"{dist}.dist-info/WHEEL", f"Tag: {tag}-linux_x86_64\n")
        archive.writestr(
            f"{dist}.dist-info/METADATA",
            f"Name: sglang-kernel\nVersion: {version}\nRequires-Dist: {requirement}\n",
        )
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def test_dispatcher_library_without_python_symbols(tmp_path):
    path = wheel(
        tmp_path,
        **{"common_ops.abi3.so": library(tmp_path, "aoti_torch_cuda_nonzero_static")},
    )
    assert (
        _audit.audit_wheel(path)["common_ops.abi3.so"]["torch"]["min_torch_version"]
        == "2.11.0"
    )


@pytest.mark.parametrize(
    "symbol",
    [
        "_ZN3c104testEv",  # c10::test()
        "aoti_torch_cpu_rand_like",  # stable, but first available in 2.12
        "torch_unknown_shim",
        "_PyObject_PrivateSymbol",
        None,  # inspection error, not an empty symbol table
    ],
)
def test_bad_bundled_library_rejects_entire_wheel(tmp_path, symbol):
    path = wheel(
        tmp_path,
        **{
            "common_ops.abi3.so": library(tmp_path, "torch_call_dispatcher"),
            "libs/helper.so.1": library(tmp_path, symbol) if symbol else b"invalid ELF",
        },
    )
    with pytest.raises(RuntimeError, match="helper.so.1"):
        _audit.audit_wheel(path)


@pytest.mark.parametrize("filename", ["common_ops.abi3.so", "helper.so"])
def test_no_torch_symbols_is_not_a_successful_audit(tmp_path, filename):
    members = {filename: library(tmp_path, "not_a_torch_symbol")}
    if filename.endswith(".abi3.so"):
        members["other.abi3.so"] = library(tmp_path, "torch_call_dispatcher")
    with pytest.raises(RuntimeError, match="common_ops|No native Torch libraries"):
        _audit.audit_wheel(wheel(tmp_path, **members))


@pytest.mark.parametrize(
    "options, error",
    [
        ({"requirement": "torch==2.15.0"}, "lower bound"),
        ({"tag": "cp311-cp311"}, "abi3"),
        ({}, "No native Torch libraries"),
    ],
)
def test_wheel_contract(tmp_path, options, error):
    with pytest.raises(RuntimeError, match=error):
        _audit.audit_wheel(wheel(tmp_path, **options))
