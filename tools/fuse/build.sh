#!/bin/bash
# Build opbench against a preset build of this tree: tools/fuse/build.sh <preset> [out] [nvcc flags...]
# (preset sm86, sm89 or dev; out defaults to <build>/opbench).
set -e
here=$(cd "$(dirname "$0")" && pwd)
native=$here/../../native
preset=${1:-sm86}
build=$native/build/$preset
out=${2:-$build/opbench}
shift $(( $# < 2 ? $# : 2 ))
nvcc=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
case $preset in sm86) arch="-gencode arch=compute_86,code=sm_86";; sm89) arch="-gencode arch=compute_89,code=sm_89";;
  *) arch="-gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89";; esac
"$nvcc" -std=c++20 -O3 $arch -ccbin "${CXX:-g++}" "$@" -I"$native/src" -I"$native/include" "$here/opbench.cu" -o "$out" \
  "$build/libh3_kernels.a" "$build/libh3_core.a" -lcublasLt -lcuda
echo "$out"
