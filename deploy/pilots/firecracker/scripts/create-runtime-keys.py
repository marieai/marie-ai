"""Create the two runtime authentication keys in the isolated pilot namespace."""

import json
from pathlib import Path
import secrets
import subprocess

tools = Path.home() / "runtime/m3-forge-runtime-0.5.0-linux-amd64/usr/lib/m3-forge/bin"
config = Path.home() / "kubernetes-pilot/state/cluster/kubeconfig"
kubectl = [str(tools / "kubectl"), "--kubeconfig", str(config), "--context", "k3d-m3-forge-local", "-n", "m3-kube-pilot"]
name = "pilot-runtime-keys"
existing = subprocess.check_output(kubectl + ["get", "secret", name, "--ignore-not-found", "-o", "name"], text=True)
if not existing.strip():
    manifest = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {"name": name},
        "stringData": {
            "MARIE_GATEWAY_API_KEY": "mas_" + secrets.token_urlsafe(40),
            "MARIE_GATEWAY_USER_API_KEY": "mau_" + secrets.token_urlsafe(40),
        },
    }
    subprocess.run(kubectl + ["create", "-f", "-"], input=json.dumps(manifest), text=True, check=True)
