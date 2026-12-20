#!/usr/bin/env bash
# Verify the release using the pinned signing certificate, with no network access.
set -euo pipefail
assets=$(cd "${1:?pass an asset directory}" && pwd -P)
cd "$(dirname "$0")/.."
root=$PWD
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
cmp release/SHA256SUMS "$assets/SHA256SUMS"
cmp release/SHA256SUMS.cms "$assets/SHA256SUMS.cms"
pin=8232405dda184f83d17e2cd2ca264df076be1f0c0f6280b0856b65c2fe6b0571
[[ "$(openssl x509 -in release/developer-id.pem -outform DER | shasum -a 256 | awk '{print $1}')" == "$pin" ]]
# The signer is pinned above. Ignore embedded certificates and use only that leaf.
openssl cms -verify -binary -inform DER -content release/SHA256SUMS -in release/SHA256SUMS.cms \
  -nointern -certfile release/developer-id.pem -noverify -out /dev/null
cmp release/install.sh "$assets/install.sh"
cmp release/install.ps1 "$assets/install.ps1"
cd "$assets"
shasum -a 256 -c SHA256SUMS
cat shashi-one-v11.shashi.part1 shashi-one-v11.shashi.part2 | shasum -a 256 | \
  grep '^603b1eadb0c33833812cf5b1871aa9fc7262ee544f268c9eacef313574813240 '
for pkg in shashi-v11-*.zip;do unzip -tq "$pkg";done
unzip -q shashi-v11-source.zip -d "$scratch"
diff -qr "$root/native" "$scratch/native"
echo "Source, binaries and reassembled V11 verified."
