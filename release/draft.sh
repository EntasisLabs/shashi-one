#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tag=v0.1.0-rc.2
repo=${GITHUB_REPOSITORY:?}
[[ "$repo" == EntasisLabs/shashi-one && "${GITHUB_REF:?}" == refs/heads/main ]]
[[ "$(gh api "repos/$repo" --jq .private)" == true ]]
[[ "$(gh api "repos/$repo/commits/main" --jq .sha)" == "${GITHUB_SHA:?}" ]]
api="repos/$repo/releases"
find_release() {
  gh api "$api?per_page=100" --jq '.[] | select(.tag_name=="v0.1.0-rc.2") | .id'
}
id=$(find_release)
case "${1:-}" in
  prepare)
    if [[ -z "$id" ]]; then
      # Use the creation response directly. The list endpoint can lag behind.
      id=$(gh api --method POST "$api" -f tag_name="$tag" -f target_commitish="$GITHUB_SHA" \
        -F draft=true -F prerelease=true -f name="Shashi One V11 RC2 · Awaiting checks" \
        -f body="Private staging. Verification pending." --jq .id)
    fi ;;
  verify) ;;
  *) echo "Unknown operation" >&2; exit 1 ;;
esac
[[ "$id" =~ ^[0-9]+$ ]] || { echo "Expected one RC2 draft" >&2; exit 1; }
draft_check() {
  gh api "$api/$id" | jq -e --arg sha "$GITHUB_SHA" --arg tag "$tag" \
    '.draft == true and .prerelease == true and .target_commitish == $sha and .tag_name == $tag' >/dev/null
}
draft_check
echo "Working on private draft $id for $GITHUB_SHA."
if [[ "$1" == prepare ]];then exit 0;fi
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
inventory() {
  gh api "$api/$id/assets?per_page=100" | jq -er 'if length==10 and all(.[]; .state=="uploaded") then .[] | [.name,.id,.size] | @tsv else error("Expected ten complete assets") end' | LC_ALL=C sort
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
gh release edit "$tag" --repo "$repo" --title "Shashi One V11 · Native RC2" --notes-file release/notes.md
draft_check
echo "All RC2 artifacts passed verification. Release remains a draft." | tee -a "$GITHUB_STEP_SUMMARY"
