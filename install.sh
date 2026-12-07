#!/bin/sh
set -eu

REPO="sfumato-ai/tela"
ASSET="tela-linux-x86_64.tar.gz"
VERSION="${TELA_VERSION:-latest}"
INSTALL_DIR="${TELA_INSTALL_DIR:-$HOME/.local}"
[ "$INSTALL_DIR" = "/" ] || INSTALL_DIR="${INSTALL_DIR%/}"

fail() {
  printf 'tela install: %s\n' "$1" >&2
  exit 1
}

os="$(uname -s)"
[ "$os" = "Linux" ] || fail "unsupported OS '$os' (Linux x86_64 only; on Windows run install.ps1)"

arch="$(uname -m)"
case "$arch" in
  x86_64|amd64) ;;
  aarch64|arm64)
    fail "unsupported architecture '$arch' (prebuilts are x86_64 only; build from source on ARM64 / DGX Spark: https://github.com/$REPO#getting-started)"
    ;;
  *) fail "unsupported architecture '$arch' (x86_64 required)" ;;
esac

command -v tar >/dev/null 2>&1 || fail "tar is required"
command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1 || fail "curl or wget is required"

case "$VERSION" in
  latest) url="https://github.com/$REPO/releases/latest/download/$ASSET" ;;
  v*)     url="https://github.com/$REPO/releases/download/$VERSION/$ASSET" ;;
  *)      url="https://github.com/$REPO/releases/download/v$VERSION/$ASSET" ;;
esac

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
trap 'exit 130' HUP INT TERM

archive="$tmp/$ASSET"
printf 'Downloading %s (%s)...\n' "$ASSET" "$VERSION"
if command -v curl >/dev/null 2>&1; then
  curl_flags="-fsSL"
  if [ -t 2 ]; then curl_flags="-fL#"; fi
  curl "$curl_flags" --retry 3 --retry-delay 2 "$url" -o "$archive"
else
  wget -q -O "$archive" "$url"
fi

mkdir -p "$INSTALL_DIR"
rm -f "$INSTALL_DIR/bin/tela"
tar -xzf "$archive" -C "$INSTALL_DIR"

tela_bin="$INSTALL_DIR/bin/tela"
[ -x "$tela_bin" ] || fail "missing $tela_bin after extraction"
"$tela_bin" --help >/dev/null 2>&1 || fail "$tela_bin failed --help check"

printf 'Installed tela to %s\n' "$tela_bin"
"$tela_bin" doctor || true

case ":${PATH:-}:" in
  *":$INSTALL_DIR/bin:"*) ;;
  *) printf '\nAdd tela to your PATH:\n  export PATH="%s/bin:$PATH"\n' "$INSTALL_DIR" ;;
esac
