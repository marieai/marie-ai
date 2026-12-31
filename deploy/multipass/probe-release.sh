#!/usr/bin/env bash
# Sourced only for the isolated delivery probe after verifying the Helm layer.
: "${work:?}" "${module:?}" "${ca:?}" "${registry:?}" "${account:?}" "${id:?}" "${owner:?}"
: "${chart:?}" "${digest:?}" "${pulled[0]:?}" "${puller:?}"
base=$registry/$account
list=$module/scripts/flux-dev/blank-images.txt
crane() { SSL_CERT_FILE="$ca" "$work/crane" "$@"; }
# Check every local build before uploading any runtime image.
while read -r component ref; do
  [[ $component =~ ^[a-z0-9-]+$ ]]
  docker image inspect "$ref" --format '{{.Os}}/{{.Architecture}} {{.Id}}' |
    awk '$1=="linux/amd64" {print $2}' > "$work/local-$component"
  [[ -s $work/local-$component ]] || die "Expected a Linux amd64 image for $component"
done < "$list"
# A stale locally built image can contain empty migration directories.
docker run --rm --pull=never --network none --read-only --cap-drop ALL \
  --entrypoint sh "$(<"$work/local-forge")" -ec '
    for dir in prisma/migrations/*/; do
      test -s "${dir}migration.sql" || { echo "Incomplete migration: $dir" >&2; exit 1; }
    done' || die 'Rebuild the Forge prod image before publishing'
echo '{}' > "$work/images.json"
while read -r component ref; do
  repository=$component
  if [[ $component == forge ]]; then repository=$id; fi
  destination=$base/$repository:pilot
  docker image save -o "$work/image.tar" "$ref"
  crane push "$work/image.tar" "$destination" > "$work/upload.log" 2>&1 || {
    echo "Unable to upload $component to disposable registry" >&2
    exit 1
  }
  image_sha=$(crane digest "$destination")
  [[ $image_sha =~ ^sha256:[a-f0-9]{64}$ ]]
  ref_pin=$destination@$image_sha
  jq --arg name "$component" --arg pin "$ref_pin" '.[$name]=$pin' "$work/images.json" > "$work/next.json"
  mv "$work/next.json" "$work/images.json"
  echo "Published $component $image_sha"
done < "$list"
# Verify each pinned manifest with the independent reader.
printf '%s' "$puller" | jq -Rs --arg account "$account" --arg registry "$registry" \
  '{auths:{($registry):{auth:(($account+":"+.)|@base64)}}}' > "$DOCKER_CONFIG/config.json"
while read -r component ref; do
  pin=$(jq -er --arg name "$component" '.[$name]' "$work/images.json")
  [[ $(crane manifest "$pin" | jq -er .config.digest) == "$(<"$work/local-$component")" ]] ||
    die "Registry image differs from the local build for $component"
done < "$list"
# crane prints a trailing newline. Verify the exact OCI bytes before rendering.
manifest=$(crane manifest "$base/$chart@$digest")
printf '%s' "$manifest" > "$work/manifest.json"
[[ sha256:$(sha256sum "$work/manifest.json" | cut -d' ' -f1) == "$digest" ]] || die 'Unexpected chart manifest digest'
cp "${pulled[0]}" "$work/platform.tgz"
jq -n --arg archive "$work/platform.tgz" --arg sha "$(jq -er .archiveSHA256 "$work/checksums.json")" \
  --arg ns "m3-${owner:0:6}" --arg id "$id" --slurpfile images "$work/images.json" '
  {archive:$archive,archiveSHA256:$sha,namespace:$ns,release:$ns,environment:$id,operation:$id,generation:1,
   blueprint:"blank",executor:"mock",compute:"large",storageProfile:"minimal-v1",storageClass:$id,
   domain:"flux-dev.invalid",phase:"active",images:($images[0] | .application=.forge |
   .["marie-gateway"]=.gateway | .["marie-executor"]=.gateway | del(.forge,.gateway))}' > "$work/base.json"
(cd "$module" && GOWORK=off go run ./cmd/m3-publish-blank --candidate "$work") > "$work/candidate.json"
jq -e --arg digest "$digest" --slurpfile checks "$work/checksums.json" '
  .active.bytes==6442450944 and (.active.claims|length)==8 and (.images|length)==14 and
  (.phaseValuesSHA256|length)==4 and ("sha256:"+.manifestSHA256)==$digest and
  .components==($checks[0]|del(.archiveSHA256))' "$work/candidate.json" >/dev/null
echo 'Verified 13 builds, 14 image references and all four release phases'
# CRI cleanup can remove other tags that share the same image ID.
guest sudo k3s crictl images -o json | jq -r '.images[].id' > "$work/prior"
if grep -Fxf "$work/prior" "$work"/local-* >/dev/null; then
  die 'A release image already exists on the guest'
fi
