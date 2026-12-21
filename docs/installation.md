# Installation

The simplest way to install JAXNRSur is through pip:

```bash
pip install JAXNRSur
```

This will install the latest stable release and its dependencies.
JAXNRSur is built on [JAX](https://github.com/jax-ml/jax).
By default, this installs the CPU version of JAX.
If you have an NVIDIA GPU, install the CUDA-enabled version:

```bash
pip install JAXNRSur[cuda]
```

If you have an AMD GPU, install the ROCm-enabled version of JAX together with JAXNRSur.
Replace `gfx90a` (MI200 series) with your GPU's architecture:

```bash
pip install JAXNRSur "jax[rocm7-device-gfx90a]>=0.12.1" --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/
```

The [JAX installation page](https://docs.jax.dev/en/latest/installation.html#amd-gpu-linux) explains how to find the architecture and which GPUs and ROCm versions are supported.
We have tested JAXNRSur on an AMD Instinct MI250X only; other AMD GPUs that JAX supports should work.
Run `python -c "import jax; print(jax.devices())"` to check that JAX sees the GPU: without it, JAX falls back to the CPU.

If you want to install the latest version of JAXNRSur, you can clone this repo and install it locally:

```bash
git clone https://github.com/GW-JAX-Team/JAXNRSur.git
cd JAXNRSur
pip install -e .
```

We recommend using [uv](https://docs.astral.sh/uv/) to manage your Python environment.
After cloning the repository, run `uv sync` to create a virtual environment with all dependencies installed.

For an AMD GPU, add the ROCm packages after `uv sync`:

```bash
uv pip install "jax[rocm7-device-gfx90a]>=0.12.1" --extra-index-url https://repo.amd.com/rocm/whl-multi-arch/ --index-strategy unsafe-best-match
```

`uv run` keeps these packages, but a plain `uv sync` removes them; use `uv sync --inexact` instead.
Run the command again whenever the JAX version changes.
uv 0.14.0 [cannot install AMD's packages](https://github.com/ROCm/TheRock/issues/10863); use uv 0.13.17.

## Data cache

Surrogate data files are downloaded automatically from Zenodo on first use and cached in `$XDG_CACHE_HOME/.JAXNRSur` (defaults to `~/.cache/.JAXNRSur` when `XDG_CACHE_HOME` is not set).
On HPC systems where `XDG_CACHE_HOME` points to a project or scratch space, the data will be stored there automatically.
