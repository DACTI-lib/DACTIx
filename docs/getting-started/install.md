# Installation

## Requirements

| Dependency | Version | Notes |
|---|---|---|
| C++ compiler | C++20 | Clang or GCC |
| CMake | 3.20 or newer | |
| VTK | 9.4 | found with `find_package` |
| MPI | any | Open MPI or MPICH |

toml++, spdlog and libigl are downloaded by CMake during configuration, so the
first configure needs an internet connection.

=== "macOS (Homebrew)"

    ```bash
    brew install cmake vtk open-mpi
    ```

=== "Ubuntu / Debian"

    ```bash
    sudo apt install build-essential cmake libvtk9-dev libopenmpi-dev openmpi-bin
    ```

    Check that the packaged VTK is 9.4 or newer (`apt show libvtk9-dev`); if it
    is older, build VTK from source and point CMake at it with
    `-DVTK_DIR=<vtk>/lib/cmake/vtk-9.4`.

## Getting the code

```bash
git clone https://github.com/DACTI-lib/DACTIx.git
cd DACTIx
```

## Building a case

The library is built together with one example, chosen with `TARGET_NAME`. A
build directory holds one example; use one directory per example if you work
with several.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=release -DTARGET_NAME=shock_tube_multi
cmake --build build -j
```

The executable is `build/example/shock_tube_multi`. Examples that also ship a
study (`entropy_wave`, `mms`, `thin_plate`) build a second executable,
`<case>_study`, from the same `TARGET_NAME`.

!!! tip "Release builds"
    Always build simulations with `-DCMAKE_BUILD_TYPE=release`. A debug build
    is many times slower and only worth it when chasing a bug.

Next: [run the case](running.md).
