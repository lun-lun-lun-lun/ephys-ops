"""Build & optionally stage the native C11/ASan/CUDA shared libraries for wheel/non-editable installs."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "csrc"
BUILD = CSRC / "build"
BUILD_ASAN = CSRC / "build_asan"
LIBS_DIR = ROOT / "ephys_ops" / "_libs"
DEMOS_DIR = ROOT / "ephys_ops" / "_demos"


def _find_cmake() -> str:
    found = shutil.which("cmake")
    if found:
        return found
    if sys.platform == "win32":
        for root_p in (Path("C:/Program Files/Microsoft Visual Studio"), Path("C:/Program Files (x86)/Microsoft Visual Studio")):
            if root_p.is_dir():
                for cand in root_p.rglob("CMake/bin/cmake.exe"):
                    return str(cand)
    sys.exit("cmake executable not found on PATH or Visual Studio BuildTools.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ephys-ops native C11/ASan/CUDA libraries.")
    ap.add_argument("--stage-wheel", action="store_true", help="Copy built shared library & demo into ephys_ops/_libs/ and _demos/.")
    ap.add_argument("--asan", action="store_true", help="Also build the C11 ASan/UBSan fuzzer target `test_c11_asan`.")
    ap.add_argument("--cuda", action="store_true", help="Enable optional Stage 3b NVIDIA CUDA library (`-DEPHYS_OPS_ENABLE_CUDA=ON`).")
    args = ap.parse_args()

    cmake_bin = _find_cmake()
    cfg_cmd = [cmake_bin, "-S", str(CSRC), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release"]
    if args.cuda:
        cfg_cmd.append("-DEPHYS_OPS_ENABLE_CUDA=ON")
    subprocess.run(cfg_cmd, check=True)
    subprocess.run([cmake_bin, "--build", str(BUILD), "--config", "Release"], check=True)

    if args.asan:
        subprocess.run(
            [cmake_bin, "-S", str(CSRC), "-B", str(BUILD_ASAN), "-DCMAKE_BUILD_TYPE=Release", "-DEPHYS_OPS_ENABLE_ASAN=ON", "-DEPHYS_OPS_BUILD_TESTS=ON"],
            check=True,
        )
        subprocess.run([cmake_bin, "--build", str(BUILD_ASAN), "--config", "Release", "--target", "test_c11_asan"], check=True)

    if args.stage_wheel or not (args.asan or args.cuda):
        LIBS_DIR.mkdir(parents=True, exist_ok=True)
        copied = []
        for pattern in ("ephys_ops.dll", "libephys_ops.so", "libephys_ops.dylib", "ephys_ops_cuda.dll", "libephys_ops_cuda.so"):
            for cand in (BUILD / pattern, BUILD / "Release" / pattern):
                if cand.is_file():
                    dst = LIBS_DIR / cand.name
                    shutil.copy2(cand, dst)
                    copied.append(dst)
        if not copied:
            sys.exit("No compiled ephys_ops shared library found in csrc/build!")
        print("Staged native library:", [str(p) for p in copied])

        html_src = ROOT / "demos" / "ephys_ops_interactive.html"
        if html_src.is_file():
            DEMOS_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(html_src, DEMOS_DIR / html_src.name)
            print("Staged interactive demo:", DEMOS_DIR / html_src.name)


if __name__ == "__main__":
    main()
