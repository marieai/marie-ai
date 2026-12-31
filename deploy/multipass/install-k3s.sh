#!/usr/bin/env bash
set -eu
set -o pipefail
[[ $(cat /etc/m3forge-pilot-id) == "$1" && $(uname -m) == x86_64 ]]
if [[ -f /etc/systemd/system/k3s.service ]]; then
  echo 'Existing K3s installation without a host UID record. Verify identity before recovery.' >&2
  exit 1
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work" || exit
version=v1.35.12+k3s1
curl --retry 3 -fsSL "https://raw.githubusercontent.com/k3s-io/k3s/$version/install.sh" -o install.sh
curl --retry 3 -fsSL "https://github.com/k3s-io/k3s/releases/download/${version/+/%2B}/k3s" -o k3s
sha256sum -c <<'CHECK'
8598e002e61d658fed7b7542fc6d2c66d8da6eae69e088830105d2ee1ffb6d91  install.sh
441bc6a6df0a6a6dae20a7519ac574b4c460676c5e910bdfe4e4218c74e33d24  k3s
CHECK
install -m 0755 k3s /usr/local/bin/k3s
INSTALL_K3S_SKIP_DOWNLOAD=true sh install.sh server --disable traefik --disable servicelb --secrets-encryption
uid=$(/usr/local/bin/k3s kubectl get namespace kube-system -o 'jsonpath={.metadata.uid}')
[[ $uid =~ ^[a-f0-9-]{36}$ ]]
(set -C; printf '%s\n' "$uid" > /etc/m3forge-cluster-uid)
