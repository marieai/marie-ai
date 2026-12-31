#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
check_cluster
slot=${owner:0:6}
ctl=ctl-$slot
[[ -s $state/$ctl.uid && $(k get namespace "$ctl" -o 'jsonpath={.metadata.uid}') == "$(<"$state/$ctl.uid")" ]] || die 'Control namespace mismatch'
m3ctl=${M3CTL:-m3ctl}
command -v "$m3ctl" >/dev/null || die 'Set M3CTL to the built m3ctl executable'
ip=$(k get node "$vm" -o 'jsonpath={.status.addresses[?(@.type=="InternalIP")].address}')
[[ $ip =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || die 'Expected one internal IPv4 address'
multipass info "$vm" --format json | jq -e --arg vm "$vm" --arg ip "$ip" '.info[$vm].ipv4 | index($ip) != null' >/dev/null ||
  die 'Node address does not match Multipass'
work=$(mktemp -d "$state/inspection.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
ca=$(k config view --minify --raw -o 'jsonpath={.clusters[0].cluster.certificate-authority-data}')
[[ -n $ca ]] || die 'Missing CA'
k -n "$ctl" create token pilot-inspector --duration=10m |
  jq -Rse --arg vm "$vm" --arg ca "$ca" --arg server "https://$ip:6443" '
  rtrimstr("\n") | select(length>0) as $token |
  {apiVersion:"v1",kind:"Config","current-context":$vm,
   clusters:[{name:$vm,cluster:{server:$server,"certificate-authority-data":$ca}}],
   contexts:[{name:$vm,context:{cluster:$vm,user:"inspector"}}],
   users:[{name:"inspector",user:{token:$token}}]}' > "$work/config"
jq -n --arg vm "$vm" --arg uid "$(<"$state/cluster-uid")" --arg config "$work/config" \
  '[{id:$vm,context:$vm,kubeContext:$vm,clusterUID:$uid,kubeconfig:$config,revision:"pilot-v1"}]' > "$work/targets.json"
"$m3ctl" environment inspect-target --targets "$work/targets.json" --context "$vm" \
  --node "$vm" --storage-class local-path --eso external-secrets/external-secrets > "$work/report.json"
check_cluster
mv "$work/report.json" "$state/inspection.json"
echo "Private inspection report: $state/inspection.json"
