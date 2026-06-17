# Automotive Tank Native Kernels

This directory contains optional C++ acceleration kernels for the realtime path.

The Python code automatically falls back to the existing NumPy/OpenCV implementation when this module is not built. Build it only on machines where you want to benchmark or run the native path.

## Build

From the repository root:

```bash
cd automotive_tank/native
python3 -m pip install pybind11
python3 setup.py build_ext --inplace
```

This creates a local `automotive_tank_native` Python extension in this directory. The main Python scripts add `automotive_tank/native` to `sys.path`, so no package install step is required after `build_ext --inplace`.

## Provided Kernels

- `build_bev_masks`
  - Replaces the heavy BEV traversable/obstacle/observed mask generation loop.
  - Input: floor mask and camera geometry.
  - Output: `traversable`, `obstacle`, `observed` boolean arrays.

- `rollout_candidates`
  - Replaces candidate rollout and cost evaluation in the BEV lattice planner.
  - Input: BEV obstacle/observed/traversable masks and planner parameters.
  - Output: candidate path dictionaries consumed by `auto_follow_planner.py`.

## Notes

The module intentionally does not depend on OpenCV C++ libraries. It uses only pybind11 and the C++ standard library, so it is easier to build on Raspberry Pi/macOS/Linux environments.
