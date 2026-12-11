#!/usr/bin/env bash
# Windows (MSVC/Git-Bash) build of the patched FFmpeg 5.1 codec gazer used by
# --ref-tokens codec. Mirrors scripts/build_codec_gazer.sh but builds static
# libraries that MSVC can link directly.
# Usage: scripts/build_codec_gazer_win.sh <install-prefix>
set -euo pipefail

readonly URL="https://ffmpeg.org/releases/ffmpeg-5.1.tar.bz2"
readonly SHA256="32b56fb01ce90d452958ae25e91c9564abf49ed5453c127bec23c63e530aa8fa"
readonly ROOT="$(cd "$(dirname "$0")/.." && pwd)"
readonly PATCH="$ROOT/native/third_party/ffmpeg_gazer/ffmpeg-5.1.patch"

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <install-prefix>" >&2
  exit 2
fi
readonly PREFIX="$(mkdir -p "$1" && cd "$1" && pwd)"

# MSVC tools must be on PATH. Prefer an active vcvars/DevShell environment;
# fall back to locating cl.exe through common VS installations.
if ! command -v cl.exe >/dev/null 2>&1; then
  echo "error: cl.exe not found; run from a VS Developer prompt / DevShell first." >&2
  exit 2
fi
if ! command -v mingw32-make >/dev/null 2>&1; then
  echo "error: mingw32-make not found; install a MinGW-w64 toolchain on PATH." >&2
  exit 2
fi
if ! command -v gawk >/dev/null 2>&1; then
  echo "error: gawk not found; install it before building (used for AWK=gawk below)." >&2
  exit 2
fi

readonly BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

curl -fsSL --retry 5 --retry-delay 2 -o "$BUILD/ffmpeg.tar.bz2" "$URL"
echo "$SHA256  $BUILD/ffmpeg.tar.bz2" | sha256sum -c - > /dev/null
tar -xjf "$BUILD/ffmpeg.tar.bz2" -C "$BUILD"
cd "$BUILD/ffmpeg-5.1"
patch -p1 < "$PATCH"
# H.264 motion vectors require an mpegvideo-family decoder; h263 enables that gate.
# asm/x86asm are intentionally disabled: the gazer only extracts motion vectors and
# residuals, so decode throughput is irrelevant and the C-only path stays portable.
./configure --toolchain=msvc --prefix="$PREFIX" \
  --enable-static --disable-shared --disable-programs --disable-doc \
  --disable-autodetect --disable-everything --disable-avdevice --disable-avfilter \
  --disable-swscale --disable-swresample --disable-network --disable-asm --disable-x86asm \
  --enable-decoder=h264 --enable-decoder=h263 \
  --enable-demuxer=mov --enable-protocol=file

# MSYS make mangles FFmpeg 5.1's /showIncludes dependency awk rule; disable dep generation for this one-shot build.
make_no_dep="CCDEP=: CXXDEP=: ASDEP=: HOSTCCDEP=:"
mingw32-make AWK=gawk $make_no_dep -j"$(nproc 2>/dev/null || echo 8)"
mingw32-make AWK=gawk $make_no_dep install
# CMake consumes a Windows-style path; convert the MSYS prefix so the hint is copy-pasteable.
PREFIX_WIN="$(cygpath -m "$PREFIX" 2>/dev/null || echo "$PREFIX")"
echo "codec gazer installed in $PREFIX: configure tela with -DTELA_CODEC_GAZER_ROOT=$PREFIX_WIN"
