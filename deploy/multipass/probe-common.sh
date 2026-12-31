#!/usr/bin/env bash
# Shared guards and cleanup for disposable Multipass tests.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

check_slot() {
  check_cluster
  [[ -s $state/$ns.uid && $(<"$state/$ns.uid") == "$uid" &&
    $(k get namespace "$ns" -o 'jsonpath={.metadata.uid}') == "$uid" ]] ||
    die "$kind namespace mismatch"
  if declare -F check_other_namespaces >/dev/null; then check_other_namespaces; fi
}

begin_probe() {
  check_cluster
  ns=$1-${owner:0:6}
  kind=$2
  resources=$3
  [[ -s $state/$ns.uid ]] || die "Missing $kind namespace record"
  uid=$(<"$state/$ns.uid")
  check_slot
  [[ $uid =~ ^[a-f0-9-]{36}$ ]] || die "Invalid $kind UID"
  exec 9>"$state/.credential-probe.lock"
  flock -n 9 || die 'Another probe is running'
  local previous existing ip_addr
  for previous in "$state"/probe.* "$state"/probe-*.receipts; do
    [[ ! -e $previous ]] || die "Check the previous probe before retrying: $previous"
  done
  existing=$(k -n "$ns" get "$resources" -o name)
  [[ -z $existing ]] || die "Probe requires an empty ${kind,,} namespace"
  ip_addr=$(k get node "$vm" -o 'jsonpath={.status.addresses[?(@.type=="InternalIP")].address}')
  multipass info "$vm" --format json | jq -e --arg vm "$vm" --arg ip "$ip_addr" '.info[$vm].ipv4 | index($ip) != null' >/dev/null ||
    die 'Node address does not match Multipass'
  bridge=$(ip -j -4 route get "$ip_addr" | jq -er '.[0] | select(.dev|startswith("mpqemubr")) | .prefsrc')
  [[ $bridge =~ ^10\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || die 'Expected a private Multipass bridge'
  id=probe-$(openssl rand -hex 6)
  receipts=$state/$id.receipts
  work=$(mktemp -d "$state/probe.XXXXXXXX")
  trap cleanup EXIT
  trap 'exit 130' INT TERM HUP
}

create_object() {
  local api=$1 type=$2 name=$3 namespace=${4:-$ns} created
  local path="$api/namespaces/$namespace/$type/$name"
  local args=(-n "$namespace")
  if [[ $namespace == - ]]; then
    path="$api/$type/$name"
    args=()
  fi
  printf '%s pending\n' "$path" >> "$receipts"
  created=$(k "${args[@]}" create -f - -o 'jsonpath={.metadata.uid}')
  [[ $created =~ ^[a-f0-9-]{36}$ ]] || die "Missing object UID for $name"
  printf '%s %s\n' "$path" "$created" >> "$receipts"
}

# Only delete objects we created. Kubernetes checks the UID atomically.
probe_removed() {
  local remaining
  for _ in {1..20}; do
    remaining=$(k -n "$ns" get "$resources" -o name) || return 1
    if [[ $remaining != *"/$id"* ]]; then return 0; fi
    sleep 1
  done
  return 1
}
cleanup() {
  local result=$? path object_uid cleanup_failed=0
  trap '' INT TERM HUP
  trap - EXIT
  if declare -F retire_workspace >/dev/null; then
    # Run with errexit outside a conditional. Never dismantle the storage
    # or Helm access of a release whose removal has not been confirmed.
    set +e
    ( set -e; retire_workspace )
    local retired=$?
    set -e
    if (( retired )); then
      echo "Retirement incomplete. Inspect $receipts and $work before recovery." >&2
      exit 1
    fi
  fi
  stop_provider || result=1
  if [[ -s $receipts ]]; then
    if (check_slot); then
      # A lost create reply leaves ownership unresolved. Retain the ledger
      # for inspection even when all confirmed objects were deleted.
      if ! awk '{last[$1]=$2} END {for (p in last) if (last[p]=="pending") exit 1}' "$receipts"; then
        echo "Unconfirmed creation in $receipts" >&2
        cleanup_failed=1
      fi
      # Guest commands can consume stdin. Keep the ledger on a separate FD.
      while read -r -u 8 path object_uid; do
        [[ $object_uid != pending ]] || continue
        [[ $object_uid =~ ^[a-f0-9-]{36}$ ]] || { cleanup_failed=1; continue; }
        printf '{"apiVersion":"v1","kind":"DeleteOptions","preconditions":{"uid":"%s"}}' "$object_uid" |
          k delete --raw "$path" -f - >/dev/null || { cleanup_failed=1; continue; }
        if declare -F after_removal >/dev/null; then after_removal "$path" || cleanup_failed=1; fi
      done 8< <(tac "$receipts")
      if probe_removed && (( cleanup_failed == 0 )); then rm -f -- "$receipts"; else result=1; fi
    else
      result=1
    fi
  fi
  rm -rf -- "$work"
  if ((result)); then
    echo "Probe $id failed. Check $ns for residual probe objects before retrying." >&2
  else
    echo "Temporary provider stopped and test objects removed"
  fi
  exit "$result"
}
