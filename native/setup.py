from pathlib import Path

from setuptools import Extension, setup

try:
    import pybind11
except ImportError as exc:
    raise SystemExit("pybind11 is required: python3 -m pip install pybind11") from exc


ROOT = Path(__file__).resolve().parent

setup(
    name="automotive_tank_native",
    version="0.1.0",
    ext_modules=[
        Extension(
            "automotive_tank_native",
            [str(ROOT / "automotive_tank_native.cpp")],
            include_dirs=[pybind11.get_include()],
            language="c++",
            extra_compile_args=["-O3", "-std=c++17"],
        )
    ],
)
