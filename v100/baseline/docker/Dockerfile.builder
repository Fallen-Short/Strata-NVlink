# syntax=docker/dockerfile:1
# strata-exp-builder - toolchain only (no engine source, no output stage). Used by build_core.sh to compile the
# CORE `strata` engine, which the host cannot build at all: this box has no cmake (only docker), and the CUDA
# 12.8.1 devel image carries nvcc + cuBLAS + headers for sm_70.
#
#   docker build -t strata-exp-builder:cu128 -f Dockerfile.builder .
#
# Same toolchain choices as ../Dockerfile, which had to solve the same cmake problem:
# engine/CMakeLists.txt and engine/src/nemochonk/CMakeLists.txt ask for cmake >= 3.24, but Ubuntu 22.04's apt
# cmake is 3.22, so cmake comes from a pip wheel (/usr/local/bin/cmake is ahead of /usr/bin on PATH) and ninja
# from apt.

ARG BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu22.04
FROM ${BASE_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ninja-build python3 python3-pip ca-certificates git \
    && pip3 install --no-cache-dir --upgrade cmake \
    && rm -rf /var/lib/apt/lists/* \
    && cmake --version | head -1 && ninja --version && nvcc --version | tail -1

# CUDA 12.8 deprecated sm_70; every compile otherwise becomes a wall of warnings that hides real diagnostics.
ENV CUDA_FLAGS_DEFAULT="-Wno-deprecated-gpu-targets"
