#!/bin/bash
# Shashi One V11 native candidate. Local account only.
set -euo pipefail
umask 077
fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $# -ge 1 && $# -le 2 ]] || fail 'Usage: bash install.sh LOCAL_DIRECTORY_OR_HTTPS_URL [auto|metal|cpu|rocm]'
[[ -n ${HOME:-} && "$HOME" == /* && "$HOME" != / ]] || fail 'An absolute home directory is required.'
base=${1%/}
platform=$(uname -s)
case "$platform-$(uname -m)-${2:-auto}" in
  Darwin-arm64-auto|Darwin-arm64-metal)
    target=macos-arm64-metal
    digest=79eed5b2c7d523ebe525c47a8733044e7ad8f55d1dec29ef3ae5ee13b854e26c ;;
  Linux-x86_64-auto|Linux-x86_64-cpu)
    target=linux-x86_64-cpu
    digest=5c4038e20cea411dac01c547fd5dd54c806959e26c99d724ab9658f4beff8720 ;;
  Linux-x86_64-rocm)
    target=linux-x86_64-rocm
    digest=a6268788085809d242f409f0be53d6c4b2d0a197569422d7ec906961885d1b48 ;;
  *) fail 'Choose a compatible Mac or Linux build. On Windows, extract the CUDA ZIP.' ;;
esac
parent="$HOME/.local/share/shashi"
bin="$HOME/.local/bin"
dest="$parent/v11-${digest:0:12}"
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
mkdir -p "$bin" "$parent"
tmp=$(mktemp -d "$parent/.install.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
fetch() {
  local name="$1" hash="$2"
  if [[ "$base" == https://* ]]; then
    curl --proto '=https' --proto-redir '=https' --fail --location --retry 2 --output "$tmp/$name" "$base/$name"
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
case ":$PATH:" in
  *":$bin:"*) run=shashi ;;
  *) run='"$HOME/.local/bin/shashi"' ;;
esac
if [[ "$target" == *-rocm ]]; then run="$run --backend rocm"; fi
printf 'Start local chat with %s serve\n' "$run"
