#!/bin/bash
# Shashi One V11. Run only after the complete installer has arrived.
install_shashi() (
set -euo pipefail
umask 077
fail() { printf '%s\n' "$*" >&2; exit 1; }
start=0
if [[ ${1:-} == --start ]]; then start=1; shift; fi
base=https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-preview.1
case "${1:-}" in
  auto|metal|cpu|rocm|'') ;;
  *) base=${1%/}; shift ;;
esac
[[ $# -le 1 ]] || fail 'Usage: bash install.sh [--start] [LOCAL_DIRECTORY_OR_HTTPS_URL] [auto|metal|cpu|rocm]'
[[ -n ${HOME:-} && "$HOME" == /* && "$HOME" != / ]] || fail 'An absolute home directory is required.'
platform=$(uname -s)
case "$platform-$(uname -m)-${1:-auto}" in
  Darwin-arm64-auto|Darwin-arm64-metal)
    target=macos-arm64-metal
    digest=39ab0bf39f6b7561ccb27484870086cca6ff282a6ae7e7b479d31963678f0d0b
    executable=12d546257788f1ce4a75d2d947e22988e2323fc747ab97284f583b9c7001c6c5 ;;
  Linux-x86_64-auto|Linux-x86_64-cpu)
    target=linux-x86_64-cpu
    digest=19e6d7638c14b15dd0c4729e57186d35f83e415b9f1c5e18725772aaa999676e
    executable=d9f549b7f0898040273e789c977dc5f21120d427cc1dd9eafb5e5493cb70bb96 ;;
  Linux-x86_64-rocm)
    target=linux-x86_64-rocm
    digest=13afc5f97e2023c62cfcd27341d3111379b54b08704e0fffc45f19197f16f048
    executable=cde2eea0ac8d86e65052cd3eb609af8d3400999f4822cda355bcb09d07199224 ;;
  *) fail 'Choose a compatible Mac or Linux build. On Windows, use the PowerShell installer.' ;;
esac
parent="$HOME/.local/share/shashi"
bin="$HOME/.local/bin"
dest="$parent/v11-${digest:0:12}"
unset SHASHI_MODEL
finish_install() {
  local run=shashi
  case ":$PATH:" in
    *":$bin:"*) ;;
    *) run='"$HOME/.local/bin/shashi"' ;;
  esac
  if [[ "$target" == *-rocm ]]; then run="$run --backend rocm"; fi
  printf 'Start local chat with %s serve\nOpen http://127.0.0.1:8787 after startup.\n' "$run"
  if [[ $start == 1 ]]; then
    if [[ "$target" == *-rocm ]]; then exec "$bin/shashi" --backend rocm serve; fi
    exec "$bin/shashi" serve
  fi
}
if [[ -L "$bin/shashi" && $(readlink "$bin/shashi") == "$dest/shashi" && -x "$dest/shashi" ]]; then
  if [[ "$platform" == Darwin ]]; then
    actual=$(shasum -a 256 "$dest/shashi")
  else
    actual=$(sha256sum "$dest/shashi")
  fi
  [[ ${actual%% *} == "$executable" ]] || fail "Installed executable changed. Inspect $dest before reinstalling."
  "$dest/shashi" verify
  finish_install
  exit 0
fi
for path in "$bin/shashi" "$dest"; do
  [[ ! -e "$path" && ! -L "$path" ]] || fail "Already installed or occupied: $path"
done
command -v unzip >/dev/null || fail 'This installer requires unzip.'
if [[ "$base" == https://* ]]; then
  command -v curl >/dev/null || fail 'This installer requires curl for HTTPS downloads.'
elif [[ -d "$base" ]]; then
  base=$(cd -- "$base" && pwd -P)
else
  fail 'Specify a local folder or HTTPS URL.'
fi
if [[ "$platform" == Linux ]]; then
  for flag in avx512_bf16 avx512_vnni avx512bw avx512dq; do
    grep -qw "$flag" /proc/cpuinfo || fail "This Linux build needs $flag. See the hardware guide."
  done
fi
printf 'Installing Shashi One for %s in %s (2.98 GB model).\n' "$target" "$dest"
mkdir -p "$bin" "$parent"
tmp=$(mktemp -d "$parent/.install.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
fetch() {
  local name="$1" hash="$2"
  if [[ "$base" == https://* ]]; then
    curl --progress-bar --proto '=https' --proto-redir '=https' --fail --location --retry 2 --output "$tmp/$name" "$base/$name"
  elif [[ "$platform" == Darwin ]]; then
    cp -c "$base/$name" "$tmp/$name" || cp "$base/$name" "$tmp/$name"
  else
    cp --reflink=auto "$base/$name" "$tmp/$name"
  fi
  if [[ "$platform" == Darwin ]]; then
    (cd "$tmp"; printf '%s  %s\n' "$hash" "$name" | shasum -a 256 -c -)
  else
    (cd "$tmp"; printf '%s  %s\n' "$hash" "$name" | sha256sum -c -)
  fi
}
pkg="shashi-v11-$target.zip"
fetch "$pkg" "$digest"
unzip -q "$tmp/$pkg" -d "$tmp"
rm "$tmp/$pkg"
model=shashi-one-v11.shashi
if [[ "$base" != https://* && -f "$base/$model" ]]; then
  fetch "$model" 603b1eadb0c33833812cf5b1871aa9fc7262ee544f268c9eacef313574813240
else
  fetch "$model.part1" c57860dea5625f468ac175c866a7acbd82d5d7e8081c3c75c18acfaea1e07f04
  mv "$tmp/$model.part1" "$tmp/$model"
  fetch "$model.part2" f9d3b6e4bdc829e3544ec21001c088d63fb717d6eb7f2626e3ec1eace050ad5f
  cat "$tmp/$model.part2" >> "$tmp/$model"
  rm "$tmp/$model.part2"
  if [[ "$platform" == Darwin ]]; then
    (cd "$tmp"; printf "%s  %s\n" 603b1eadb0c33833812cf5b1871aa9fc7262ee544f268c9eacef313574813240 "$model" | shasum -a 256 -c -)
  else
    (cd "$tmp"; printf "%s  %s\n" 603b1eadb0c33833812cf5b1871aa9fc7262ee544f268c9eacef313574813240 "$model" | sha256sum -c -)
  fi
fi
chmod 700 "$tmp/shashi"
chmod 600 "$tmp/shashi-one-v11.shashi"
unset SHASHI_MODEL
"$tmp/shashi" verify
mv "$tmp" "$dest"
trap - EXIT
ln -s "$dest/shashi" "$bin/shashi"
finish_install
)
install_shashi "$@"
