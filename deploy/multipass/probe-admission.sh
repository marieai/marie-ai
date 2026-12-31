#!/usr/bin/env bash
# Sourced by the release probe. Only the two unprivileged accounts persist
# during the check. All Pod requests go through server-side dry run.
: "${module:?}" "${work:?}" "${workload:?}" "${here:?}"
check_slot
k get namespace "$workload" -o json | jq -e '
  .metadata.labels | .["pod-security.kubernetes.io/enforce"]=="restricted" and
  (.["pod-security.kubernetes.io/enforce-version"] // "latest")=="latest"' >/dev/null ||
  die 'Workload namespace must enforce the latest Restricted Pod Security rules'
existing=$(k -n "$workload" get pods,pvc,deployments,statefulsets,jobs -o name)
[[ -z $existing ]] || die 'Admission check requires an empty workload namespace'
(cd "$module" && GOWORK=off go build -o "$work/m3ctl" ./cmd/m3ctl)
for phase in infrastructure migrating active suspended; do
  check_slot
  approved=$(jq -er --arg p "$phase" '.phaseValuesSHA256[$p]' "$work/candidate.json")
  jq --arg p "$phase" --slurpfile candidate "$work/candidate.json" '
    .phase=$p | if $p=="suspended" then .retained=$candidate[0].active.claims else . end' \
    "$work/base.json" > "$work/phase.json"
  "$work/m3ctl" environment render --file "$work/phase.json" --manifests --approved-values-sha256 "$approved" |
    yq -o=json -I=0 '.' | jq -s '.' > "$work/objects.json"
  jq -f "$here/admission-pods.jq" "$work/objects.json" > "$work/pods.json"
  case "$phase" in
    infrastructure) hooks=2 ;;
    migrating) hooks=3 ;;
    *) hooks=0 ;;
  esac
  jq -e --argjson hooks "$hooks" '
    ([.[]|select(.kind=="Job" and .metadata.annotations["helm.sh/hook"])]|length)==$hooks' "$work/objects.json" >/dev/null
  count=$(jq -er --argjson hooks "$hooks" '.items|length|select(.==12+$hooks)' "$work/pods.json")
  if [[ $phase == infrastructure ]]; then
    for service_account in "$workload" "$workload-m3forge"; do
      jq -e --arg name "$service_account" '.[]|select(.kind=="ServiceAccount" and .metadata.name==$name)' "$work/objects.json" |
        create_object /api/v1 serviceaccounts "$service_account" "$workload"
    done
    # Confirm that the submitter is subject to enforcement too.
    if jq '.items[0] | .spec.containers[0].securityContext.allowPrivilegeEscalation=true' "$work/pods.json" |
      k -n "$workload" create --dry-run=server -f - > "$work/deny" 2>&1; then
      die 'Pod Security negative control was accepted'
    fi
    grep -q 'violates PodSecurity "restricted:.*allowPrivilegeEscalation' "$work/deny" ||
      die 'Expected a Restricted Pod Security denial'
  fi
  k -n "$workload" create --dry-run=server --validate=strict -f - -o name < "$work/pods.json" > "$work/admitted"
  [[ $(grep -c '^pod/' "$work/admitted") == "$count" ]] || die "Incomplete admission for $phase"
  echo "Restricted Pod admission: $phase $count templates including $hooks hooks"
done
