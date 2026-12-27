# syntax=docker/dockerfile:1
# strata-exp - custom Strata NemoChonk build (ncx / strata-nemochonk) for the 2x V100-SXM2-16GB rig (32 GB pooled over NVLink).
#
# Two named build contexts (BuildKit, docker >= 20.10):
#     --build-context src=<directory containing engine/>      (prepared by docker_build.sh: source at a pinned commit + patches applied)
#     --build-context v100=<directory containing baseline/docker/entrypoint.sh>
#
# Build args:
#   BASE_IMAGE     builder CUDA toolkit image (must be CUDA 12.x for Volta)   [nvidia/cuda:12.8.1-devel-ubuntu22.04]
#   RUNTIME_IMAGE  runtime base with libcudart + libcublas                     [nvidia/cuda:12.8.1-runtime-ubuntu22.04]
#   ARCH           CUDA architectures, e.g. 70 or 70;75;80;86;89;90;120a       [70]
#   TARGETS        cmake targets to build                                      [ncx strata-nemochonk nc_unit_test]
#   JOBS REF PATCHES COMMIT                                                     (metadata only, written to /opt/strata-exp/BUILD.json)

# FROM-time args must be declared in the global scope (before the first FROM).
ARG BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu22.04
ARG RUNTIME_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu22.04

FROM ${BASE_IMAGE} AS builder

ARG ARCH=70
ARG TARGETS="ncx strata-nemochonk nc_unit_test"
ARG JOBS=8
# sm_70 is deprecated in the CUDA 12 toolchain; without this the compile is a wall of warnings.
ARG CUDA_FLAGS="-Wno-deprecated-gpu-targets"

# `engine/src/nemochonk/CMakeLists.txt:4` asks for cmake >= 3.24, but Ubuntu 22.04's apt cmake is 3.22 and
# configure dies with "CMake Error at CMakeLists.txt:4 (cmake_minimum_required)" - so cmake comes from a
# pip wheel (/usr/local/bin/cmake, ahead of /usr/bin on PATH) while ninja stays from apt.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ninja-build python3 python3-pip ca-certificates \
    && pip3 install --no-cache-dir --upgrade cmake \
    && rm -rf /var/lib/apt/lists/* \
    && cmake --version | head -1

COPY --from=src . /src
WORKDIR /build

RUN cmake -S /src/engine/src/nemochonk -B /build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES=${ARCH} \
        -DNEMOCHONK_PTXAS_VERBOSE=ON \
        -DCMAKE_CUDA_FLAGS="${CUDA_FLAGS}" \
    && cmake --build /build --target ${TARGETS} -j ${JOBS} \
    && mkdir -p /out/lib \
    && for t in ${TARGETS}; do \
         bin="$(find /build -maxdepth 2 -type f -name "$t" -perm -u+x | head -1)"; \
         test -n "$bin" || { echo "strata-exp build: target $t not found" >&2; exit 1; }; \
         cp "$bin" /out/; \
       done \
    && /out/ncx --version
# The -v ptxas output (register counts, spill lines) is in the `docker build` log itself; `docker_build.sh`
# saves that log next to the image tag so spills can be diffed between labels.

# ---- metadata (not part of the compile cache key: written last) ----
ARG REF=unknown
ARG PATCHES=none
ARG COMMIT=unknown
ARG ARCH_LABEL=""
RUN printf 'ref=%s\ncommit=%s\npatches=%s\narch=%s\nbuilt_by=strata-exp docker build\n' \
        "${REF}" "${COMMIT}" "${PATCHES}" "${ARCH}" > /out/BUILD.json \
    && cat /out/BUILD.json

FROM ${RUNTIME_IMAGE} AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libnuma1 curl procps iproute2 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /out/ /opt/strata-exp/
COPY --from=v100 baseline/docker/entrypoint.sh /usr/local/bin/strata-exp
RUN chmod 0755 /usr/local/bin/strata-exp /opt/strata-exp/* 2>/dev/null || true \
    && ldconfig

ENV LD_LIBRARY_PATH=/opt/strata-exp/lib
WORKDIR /data
EXPOSE 8080

# Deliberately no HEALTHCHECK: the same image runs bench/golden/gens, and a server-only probe would
# report every measurement run as unhealthy. Check /health from the harness instead:
#   docker exec <ctr> curl -fsS http://127.0.0.1:8080/health
ENTRYPOINT ["/usr/local/bin/strata-exp"]
