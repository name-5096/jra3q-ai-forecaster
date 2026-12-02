"""
compile_fortran.py - Automated Compiler Script for Fortran HPC Dynamic Core
Compiles fluid_calculus_3d.f90, conv3d_tensor.f90, thermo_sounding.f90, and c_bridge.f90 into libmeteorology_core.dll / .so
"""

import os
import sys
import shutil
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FORTRAN_DIR = os.path.join(BASE_DIR, "fortran_core")

def compile_core():
    # Detect available Fortran compiler
    compilers = ["gfortran", "flang", "ifx", "ifort"]
    chosen_compiler = None
    for c in compilers:
        if shutil.which(c):
            chosen_compiler = c
            break

    if not chosen_compiler:
        print("⚠️ No Fortran compiler (gfortran/flang/ifx) detected on system.")
        print("💡 The system will seamlessly run with the optimized NumPy SIMD Fallback Engine.")
        return False

    is_windows = sys.platform.startswith("win")
    out_name = "libmeteorology_core.dll" if is_windows else "libmeteorology_core.so"
    out_path = os.path.join(FORTRAN_DIR, out_name)

    src_files = [
        os.path.join(FORTRAN_DIR, "fluid_calculus_3d.f90"),
        os.path.join(FORTRAN_DIR, "conv3d_tensor.f90"),
        os.path.join(FORTRAN_DIR, "thermo_sounding.f90"),
        os.path.join(FORTRAN_DIR, "c_bridge.f90")
    ]

    cmd = [
        chosen_compiler,
        "-O3",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-unused-dummy-argument",
        *src_files,
        "-o",
        out_path
    ]

    print(f"⚡ Compiling Fortran HPC Core with {chosen_compiler}: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and os.path.exists(out_path):
        print(f"✅ Successfully compiled Fortran Native Core: {out_path}")
        return True
    else:
        print(f"Compilation error: {res.stderr}")
        return False

if __name__ == "__main__":
    compile_core()
