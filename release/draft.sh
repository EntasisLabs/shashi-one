#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tag=v0.1.0-preview.1
repo=${GITHUB_REPOSITORY:?}
[[ "$repo" == EntasisLabs/shashi-one && ( "${GITHUB_REF:?}" == refs/heads/main || "$GITHUB_REF" == refs/heads/codex/shashi-public-preview ) ]]
[[ "$(gh api "repos/$repo" --jq .private)" == true ]]
[[ "$(gh api "repos/$repo/commits/${GITHUB_REF#refs/heads/}" --jq .sha)" == "${GITHUB_SHA:?}" ]]
api="repos/$repo/releases"
find_release() {
  gh api "$api?per_page=100" --jq '.[] | select(.tag_name=="v0.1.0-preview.1") | .id'
}
id=$(find_release)
case "${1:-}" in
  prepare)
    if [[ -z "$id" ]]; then
      # Use the creation response directly. The list endpoint can lag behind.
      id=$(gh api --method POST "$api" -f tag_name="$tag" -f target_commitish="$GITHUB_SHA" \
        -F draft=true -F prerelease=true -f name="Shashi One V11 Preview 1 · Awaiting checks" \
        -f body="Private staging. Verification pending." --jq .id)
    fi ;;
  verify) ;;
  *) echo "Unknown operation" >&2; exit 1 ;;
esac
[[ "$id" =~ ^[0-9]+$ ]] || { echo "Expected one Preview 1 draft" >&2; exit 1; }
draft_check() {
  gh api "$api/$id" | jq -e --arg sha "$GITHUB_SHA" --arg tag "$tag" \
    '.draft == true and .prerelease == true and .target_commitish == $sha and .tag_name == $tag' >/dev/null
}
draft_check
echo "Working on private draft $id for $GITHUB_SHA."
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
if [[ "$1" == prepare ]]; then
  # Keep the original candidate intact. Reuse its exact model parts inside
  # GitHub so preparing the preview requires only a small local upload.
  source_id=$(gh api "$api?per_page=100" --jq '.[] | select(.tag_name=="v0.1.0-rc.2" and .draft) | .id')
  if [[ -z "$source_id" ]]; then
    echo "No private RC2 draft. Upload both model parts manually."
    exit 0
  fi
  [[ "$source_id" =~ ^[0-9]+$ && "$source_id" != "$id" ]]
  for part in shashi-one-v11.shashi.part{1,2}; do
    hash=$(awk -v name="$part" '$2==name {print $1}' release/SHA256SUMS)
    [[ "$hash" =~ ^[0-9a-f]{64}$ ]]
    if gh api "$api/$id/assets" | jq -e --arg p "$part" 'any(.[]; .name==$p)' >/dev/null; then
      echo "$part already staged. Verification will check its contents."
      continue
    fi
    asset=$(gh api "$api/$source_id/assets" | jq -er --arg p "$part" --arg d "sha256:$hash"       '.[] | select(.name==$p and .digest==$d and .state=="uploaded") | .id')
    [[ "$asset" =~ ^[0-9]+$ ]]
    gh api -H 'Accept: application/octet-stream' "$api/assets/$asset" > "$work/$part"
    printf '%s  %s\n' "$hash" "$work/$part" | sha256sum -c -
    draft_check
    gh release upload "$tag" "$work/$part" --repo "$repo"
    rm "$work/$part"
  done
  draft_check
  exit 0
fi
inventory() {
  gh api "$api/$id/assets?per_page=100" | jq -er 'if length==11 and all(.[]; .state=="uploaded") then .[] | [.name,.id,.size] | @tsv else error("Expected eleven complete assets") end' | LC_ALL=C sort
}
inventory > "$work/before"
{ awk '{print $2}' release/SHA256SUMS; printf '%s\n' SHA256SUMS SHA256SUMS.cms; } | LC_ALL=C sort >"$work/expected"
cut -f1 "$work/before" |diff -u "$work/expected" -
mkdir "$work/assets"
while IFS=$'\t' read -r name asset size; do
  [[ "$asset" =~ ^[0-9]+$ && "$name" =~ ^[a-zA-Z0-9._-]+$ ]]
  gh api -H 'Accept: application/octet-stream' "$api/assets/$asset" > "$work/assets/$name"
  test "$(wc -c < "$work/assets/$name")" -eq "$size"
done < "$work/before"
bash release/verify.sh "$work/assets"
inventory > "$work/after"
cmp "$work/before" "$work/after"
draft_check
gh release edit "$tag" --repo "$repo" --title "Shashi One V11 · Public Preview 1" --notes-file release/notes.md
draft_check
echo "All Preview 1 artifacts passed verification. Release remains a draft." | tee -a "$GITHUB_STEP_SUMMARY"
