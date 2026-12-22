# RASPA 3 - Installation Guide

RASPA 3 is a modern Monte Carlo simulation package built with C++ modules (C++23 on Windows, C++26 on Linux and macOS).
Pre-built binaries are **statically linked** and do not require external runtime libraries.
If you only want to *use* classical RASPA 3, download a pre-built package.
To use **MBX many-body potentials** or develop from source, follow Section 2 below.

---

## 1. Quick Start (Pre-built Classical RASPA 3 Packages)

Official classical releases are published on the upstream GitHub Releases tab:

| Platform        | File suffix | Example                                      |
| --------------- | ----------- | -------------------------------------------- |
| Conda           | -           | `conda install -c conda-forge raspa3 raspalib` |
| Debian / Ubuntu | `.deb`      | `raspa-{VERSION}-{OS}-{ARCH}-{AVX}.deb`      |
| RPM-based Linux | `.rpm`      | `raspa-{VERSION}-{OS}-{ARCH}-{AVX}.rpm`      |
| macOS           | `.pkg`      | `raspa-{VERSION}-mac-{ARCH}.pkg`             |
| Windows         | `.exe`      | `raspa-{VERSION}-windows-{ARCH}-{AVX}.exe`   |

---

## 2. Building from Source (RASPA3-MBX & Classical)

### 2.1 Prerequisites

| Package                | Min. version |
| ---------------------- | ------------ |
| clang / clang++        | 18 (20+ recommended) |
| cmake                  | 4.3.0        |
| ninja                  | 1.11         |
| python                 | 3.11         |
| BLAS + LAPACK + FFTW3  | double precision |
| HDF5                   | 1.12         |
| OpenMP                 | latest       |

<a id="build-public-mbx-for-the-rigid-guest-model"></a>
<a id="optional-mbx-support"></a>

### 2.2 Optional MBX Support (Recommended Conda Builds)

The `raspa-mbx-macos` (macOS) and `raspa-mbx` (Linux) presets enable `-DBUILD_MBX=ON`. By default, CMake automatically fetches MBX v1.4.0, patches out its `fftw_cleanup()` call (which otherwise invalidates process-wide FFTW plans), enables RASPA's direct-polarization derivative hooks, and compiles MBX with the same compiler and C++ runtime—no separate MBX build step is needed.

#### macOS (Apple Silicon & Intel, Conda)

```bash
git clone https://github.com/Chung-Research-Group/RASPA3-MBX.git
cd RASPA3-MBX
conda env create -f env-mbx-macos.yml
conda activate raspa3-mbx
cmake --preset raspa-mbx-macos
cmake --build build-mbx-app --target raspa3 --parallel 4
```

#### Linux (x86-64, Conda)

```bash
git clone https://github.com/Chung-Research-Group/RASPA3-MBX.git
cd RASPA3-MBX
conda env create -f env-mbx.yml
conda activate raspa3-mbx
cmake --preset raspa-mbx
cmake --build build-mbx-app --target raspa3 --parallel 4
```

> **Using an external MBX installation (optional):** If you prefer to link against a separately installed MBX prefix, pass `-DMBX_ROOT=/path/to/mbx` (or export `MBX_ROOT`) when running `cmake`. It must be compiled with the same compiler and C++ standard library (`libc++` on macOS, `libstdc++` on Linux) as RASPA3:
>
> ```bash
> (
>   set -e
>   mbx_src=$(mktemp -d)
>   git clone --depth 1 --branch v1.4.0 https://github.com/paesanilab/MBX.git "$mbx_src"
>   cd "$mbx_src"
>   autoreconf -fi
>   FFTW_HOME="$CONDA_PREFIX" CC="$CONDA_PREFIX/bin/clang" CXX="$CONDA_PREFIX/bin/clang++" \
>     LDFLAGS="-L$CONDA_PREFIX/lib" ./configure --prefix="$CONDA_PREFIX"
>   make -j4
>   make install
> )
> ```
>
> For air-gapped (offline) in-tree builds, pass `-DFETCHCONTENT_SOURCE_DIR_MBX=/path/to/MBX-1.4.0`. For a classical-only build without MBX, use `--preset raspa-classical-macos` (macOS) or `--preset raspa-classical` (Linux).

### 2.3 macOS (Homebrew, without Conda)

Install Homebrew's LLVM toolchain (which includes C++ module metadata), `lld`, `libomp`, `fftw`, `ninja`, and `cmake` (Ensure Xcode Command Line Tools are installed via `xcode-select --install`):

**With MBX enabled (`raspa-mbx-homebrew`):**

```zsh
brew install llvm lld libomp fftw ninja cmake
export PATH="$(brew --prefix llvm)/bin:$PATH"
git clone https://github.com/Chung-Research-Group/RASPA3-MBX.git
cd RASPA3-MBX
cmake --preset raspa-mbx-homebrew
cmake --build build-mbx-app --target raspa3 --parallel 4
```

**Classical RASPA 3 + Python bindings & unit tests (`macos-apple-silicon`):**

```zsh
brew install llvm lld libomp fftw hdf5 libaec ninja cmake lapack
export PATH="$(brew --prefix llvm)/bin:$PATH"
git clone https://github.com/Chung-Research-Group/RASPA3-MBX.git
cd RASPA3-MBX
cmake -B build --preset=macos-apple-silicon
ninja -C build
```

### 2.4 Linux System Package Builds (Classical)

#### Ubuntu 24.04

```bash
sudo apt install -y git ca-certificates cmake ninja-build \
  llvm lld clang clang-tidy libc++-dev libc++abi-dev \
  libomp-dev libclang-rt-dev libfftw3-dev python3 python3-dev \
  liblapack64-dev libblas64-dev

git clone https://github.com/Chung-Research-Group/RASPA3-MBX.git
cd RASPA3-MBX
cmake -B build --preset=linux-x86_64-core-avx2-ubuntu-24
ninja -C build
```

#### Fedora 40

```bash
sudo dnf install -y git llvm lld cmake clang clang-tools-extra ninja-build \
  libomp-devel libcxx libcxx-devel libcxxabi libcxxabi-devel \
  fftw-devel lapack64 blas64 python3 python3-devel

git clone https://github.com/Chung-Research-Group/RASPA3-MBX.git
cd RASPA3-MBX
cmake -B build --preset=linux-x86_64-core-avx2-fedora-40
ninja -C build
```

---

## 3. CMake Presets

Run `cmake --list-presets` to inspect all available presets. Common shortcuts:

| Preset                                 | Target                                       |
| -------------------------------------- | -------------------------------------------- |
| `raspa-mbx-macos`                      | macOS + Conda (`env-mbx-macos.yml`), MBX ON  |
| `raspa-mbx-homebrew`                   | macOS + Homebrew, MBX ON                     |
| `raspa-classical-macos`                | macOS + Conda, Classical (`BUILD_MBX=OFF`)   |
| `raspa-mbx`                            | Linux + Conda (`env-mbx.yml`), MBX ON        |
| `raspa-classical`                      | Linux + Conda, Classical (`BUILD_MBX=OFF`)   |
| `macos-apple-silicon`                  | macOS Apple Silicon + Homebrew (full suite)  |
| `linux-x86_64-core-avx2-ubuntu-24`     | Ubuntu 24.04, AVX2                           |
| `windows_conda_raspa3`                 | Windows + Conda                              |

---

Need help? Open an issue on [GitHub](https://github.com/Chung-Research-Group/RASPA3-MBX/issues).
