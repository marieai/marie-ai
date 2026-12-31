#!/usr/bin/env bash
# One operator writes only this slot. Flux is the only Helm reconciler.
: "${work:?}" "${ns:?}" "${workload:?}" "${history:?}" "${module:?}" "${id:?}" "${branch:?}"
# shellcheck source=/dev/null
source "$module/scripts/flux-dev/render-phase.sh"
publish_slot() {
  local stage=$1 parent deadline live
  : "${git_writer:?}" "${repo:?}" "${dir:?}"
  check_slot
  parent=$(git -C "$work/desired" rev-parse HEAD)
  git -C "$work/desired" add -- "environments/$workload"
  git -C "$work/desired" -c user.name=Pilot -c user.email=pilot@example.invalid commit -qm "Rehearse $stage"
  revision=$(git -C "$work/desired" rev-parse HEAD)
  git_remote "$git_writer" push -q "--force-with-lease=refs/heads/$branch:$parent" "$repo" "$branch"
  k -n "$ns" annotate gitrepository "$id" reconcile.fluxcd.io/requestedAt="$revision" --overwrite >/dev/null
  deadline=$((SECONDS+720))
  while (( SECONDS < deadline )); do
    live=$(k -n "$ns" get kustomization "$id" -o json)
    if jq -e --arg rev "$branch@sha1:$revision" '
      .status.lastAppliedRevision==$rev and .status.observedGeneration==.metadata.generation and
      any(.status.conditions[]?;.type=="Ready" and .status=="True")' <<< "$live" >/dev/null; then
      echo "Flux applied $stage at $revision"
      check_slot
      return
    fi
    if [[ -f $dir/release.yaml ]]; then
      k -n "$ns" get helmrelease platform --ignore-not-found -o json > "$work/observed"
      if jq -e 'any(.status.conditions[]?; .type=="Stalled" and .status=="True")' "$work/observed" >/dev/null &&
         [[ -s $work/observed ]]; then die "Helm stalled on $stage"; fi
    fi
    sleep 4
  done
  die "Flux timeout on $stage"
}

check_claims() {
  k get pv -o json > "$work/pvs" || return 1
  k -n "$workload" get pvc -o json | jq -eS --arg id "$id" --arg ns "$workload" \
      --slurpfile pvs "$work/pvs" --slurpfile budget "$work/budget" '
    select((.items|length)==($budget[0].claims|length)) |
    [.items[] | . as $c | .metadata.name as $n |
      ($pvs[0].items[]|select(.metadata.name==($id+"-"+$n))) as $v |
      select($c.status.phase=="Bound" and $c.spec.storageClassName==$id and
        $c.spec.volumeName==$v.metadata.name and $v.spec.claimRef.uid==$c.metadata.uid and
        $v.spec.claimRef.namespace==$ns and $v.status.phase=="Bound") |
      {name:$n,uid:$c.metadata.uid,pv:$v.metadata.uid}] | sort_by(.name) |
    select(map($ns+"/"+.name)==($budget[0].claims|keys))' > "$work/current" || return 1
  if [[ -s $work/bound ]]; then
    jq -se '.[0] - .[1] == []' "$work/bound" "$work/current" >/dev/null || return 1
  fi
  mv "$work/current" "$work/bound"
}

advance_slot() {
  local phase=$1 approved live release_uid
  approved=$(jq -er --arg p "$phase" '.phaseValuesSHA256[$p]' "$work/candidate.json")
  : "${digest:?}"
  local ctl=$ns
  ctl=$ctl ns=$workload hist=$history chart=$id DEV=$work pack=$work app_name="" render_release
  publish_slot "$phase"
  live=$(k -n "$ns" get helmrelease platform -o json)
  release_uid=$(jq -er --arg sha "$digest" --arg hash "$approved" --arg phase "$phase" \
      --arg name "$workload" --arg chart "$id" --arg hist "$history" '
    select(.metadata.annotations["marie.ai/values-sha256"]==$hash and .spec.chartRef.name==$chart and
      .spec.targetNamespace==$name and .spec.releaseName==$name and .spec.storageNamespace==$hist and
      .spec.values.marie.global.lifecycle.phase==$phase and .spec.serviceAccountName=="apply-workloads" and
      .status.observedGeneration==.metadata.generation and .status.lastAttemptedRevisionDigest==$sha and
      .status.history[0].status=="deployed" and any(.status.conditions[]?;.type=="Ready" and .status=="True")) |
    .metadata.uid' <<< "$live")
  [[ ! -s $work/release-uid || $release_uid == "$(<"$work/release-uid")" ]]
  printf '%s\n' "$release_uid" > "$work/release-uid"
  [[ $(jq -c .spec.values <<< "$live" | tr -d '\n' | sha256sum | cut -d' ' -f1) == "$approved" ]]
  check_claims
  if [[ $phase == infrastructure ]]; then
    k -n "$workload" get statefulset "$workload-etcd" -o json |
      jq -e '[.spec.template.spec.containers[].args[]? | select(startswith("--quota-backend-bytes"))]
        == ["--quota-backend-bytes=536870912"]' >/dev/null
    awk '{print "Project", NR+99, $1}' "$work/sizes"
  fi
  jq -c --arg git "$revision" '{phase:.metadata.annotations["marie.ai/phase"],git:$git,
    helmRevision:.status.history[0].version,chart:.status.lastAttemptedRevisionDigest,
    valuesSHA256:.metadata.annotations["marie.ai/values-sha256"]}' <<< "$live"
  storage report
  echo "$phase verified with $(jq length "$work/bound") bound claims"
}
