#!/usr/bin/env bash
# Verify discovery and run one synthetic request through the local dev gateway.
set -euo pipefail
port="${LITELLM_PORT:-4000}"
[[ "$port" =~ ^[1-9][0-9]{0,4}$ && "$port" -le 65535 ]] || exit 2
base="http://127.0.0.1:$port/v1"

for attempt in {1..40}; do
  if curl --noproxy '*' -fs --max-time 2 "$base/models" >/dev/null; then break; fi
  sleep 1
done
curl --noproxy '*' -fsS --max-time 5 "$base/models" |
  python3 -c 'import json, sys
names = [item["id"] for item in json.load(sys.stdin)["data"]]
if "marie-default" not in names:
    sys.exit("Missing marie-default")
local = [name for name in names if name.startswith("lmstudio/")]
if not local:
    sys.exit("No lmstudio/ models discovered. Check the upstream /v1/models and check_provider_endpoint.")
if len(names) != len(set(names)):
    sys.exit("Duplicate model IDs in gateway discovery")
print(f"Discovered marie-default and {len(local)} LM Studio models")'

status=$(curl --noproxy '*' -sS --max-time 5 -o /dev/null -w '%{http_code}' "$base/model/info")
[[ "$status" == 401 || "$status" == 403 ]] || {
  echo "Expected protected model info, received HTTP $status" >&2
  exit 1
}
echo "Unauthenticated model info rejected (HTTP $status)"
curl --noproxy '*' -fsS --max-time 90 "$base/chat/completions" \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer EMPTY' \
  -d '{"model":"marie-default","messages":[{"role":"user","content":"Return only the integer result of 17 plus 25."}],"max_tokens":512,"stream":false}' |
  python3 -c 'import json, sys
data = json.load(sys.stdin)
answer = data["choices"][0]["message"]["content"]
if not answer or answer.strip() != "42":
    sys.exit("The model did not return the expected answer")
print("marie-default returned 42")'
