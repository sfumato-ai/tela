#!/usr/bin/env bash
# Builds the patched FFmpeg 5.1 that --ref-tokens codec decodes with (native/third_party/ffmpeg_gazer, LGPL-2.1+).
# Usage: scripts/build_codec_gazer.sh <install-prefix>, then configure tela with -DTELA_CODEC_GAZER_ROOT=<install-prefix>
set -euo pipefail

readonly URL="https://ffmpeg.org/releases/ffmpeg-5.1.tar.bz2"
readonly SHA256="32b56fb01ce90d452958ae25e91c9564abf49ed5453c127bec23c63e530aa8fa"
readonly PATCH="$(cd "$(dirname "$0")/.." && pwd)/native/third_party/ffmpeg_gazer/ffmpeg-5.1.patch"

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <install-prefix>" >&2
  exit 2
fi

readonly PREFIX="$(mkdir -p "$1" && cd "$1" && pwd)"
readonly BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

curl -fsSL --retry 5 --retry-delay 2 -o "$BUILD/ffmpeg.tar.bz2" "$URL"
echo "$SHA256  $BUILD/ffmpeg.tar.bz2" | sha256sum -c - > /dev/null
tar -xjf "$BUILD/ffmpeg.tar.bz2" -C "$BUILD"
cd "$BUILD/ffmpeg-5.1"
patch -p1 < "$PATCH"
# FFmpeg 5.1 exports H.264 motion vectors only when a decoder of the mpegvideo family is built (CONFIG_MPEGVIDEODEC
# gates ff_print_debug_info2 in libavcodec/h264dec.c), so the h263 decoder is enabled for that alone.
./configure --prefix="$PREFIX" --enable-shared --disable-static --enable-pic --disable-asm --disable-x86asm \
  --disable-autodetect --disable-everything --disable-programs --disable-doc --disable-avdevice --disable-avfilter \
  --disable-swscale --disable-swresample --disable-network --enable-decoder=h264 --enable-decoder=h263 \
  --enable-demuxer=mov --enable-protocol=file
printf '\nSHFLAGS += -Wl,-z,origin -Wl,-rpath,\x27$$$$ORIGIN\x27\n' >> ffbuild/config.mak
make -j"$(nproc)"
make install
echo "codec gazer installed in $PREFIX: configure tela with -DTELA_CODEC_GAZER_ROOT=$PREFIX"
