#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config="${LITELLM_CONFIG_FILE:-$script_dir/config.dev.yml}"
env_file="${LITELLM_ENV_FILE:-$script_dir/.env}"
port="${LITELLM_PORT:-4000}"
workers="${LITELLM_WORKERS:-1}"
name="${LITELLM_CONTAINER_NAME:-litellm}"

[[ -f "$config" && -f "$script_dir/internal_auth.py" ]] || {
  echo 'Missing LiteLLM config or internal_auth.py' >&2
  exit 1
}
[[ "$port" =~ ^[1-9][0-9]{0,4}$ && "$port" -le 65535 && "$workers" =~ ^[1-9][0-9]*$ ]] || {
  echo 'Invalid LiteLLM port or worker count' >&2
  exit 1
}
# Keep keyless inference on loopback even if a caller passes extra CLI flags.
for arg in "$@"; do
  case "$arg" in
    --host*|--config*|--port*|--num_workers*|-h|-p|-c)
      echo "Use the launcher's settings for the bind address, port, workers and configuration." >&2
      exit 1 ;;
  esac
done
if docker container inspect "$name" >/dev/null 2>&1; then
  echo "Container $name already exists. Inspect it with docker ps -a before replacing it." >&2
  exit 1
fi

umask 077
if [[ ! -e "$env_file" ]]; then
  master_key="${LITELLM_MASTER_KEY:-sk-$(openssl rand -hex 32)}"
  (set -o noclobber; printf 'LITELLM_MASTER_KEY=%s\n' "$master_key" > "$env_file")
  unset master_key
  printf 'Created private LiteLLM environment file at %s\n' "$env_file"
fi
[[ -f "$env_file" && ! -L "$env_file" ]] || { echo 'Expected a regular environment file' >&2; exit 1; }
chmod 600 "$env_file"
docker_env=(--env-file "$env_file")
if [[ -n "${LITELLM_MASTER_KEY:-}" ]]; then
  docker_env+=(--env LITELLM_MASTER_KEY)
elif ! grep -q '^LITELLM_MASTER_KEY=..*' "$env_file"; then
  echo 'Set LITELLM_MASTER_KEY in the private environment file.' >&2
  exit 1
fi

printf 'Starting %s at http://127.0.0.1:%s/v1 with %s\n' "$name" "$port" "$config"
exec docker run -d --network host --name "$name" --restart unless-stopped \
  "${docker_env[@]}" \
  -e LITELLM_LOCAL_MODEL_COST_MAP=True -e LITELLM_TELEMETRY=False \
  -v "$config:/app/config.yaml:ro" \
  -v "$script_dir/internal_auth.py:/app/internal_auth.py:ro" \
  ghcr.io/berriai/litellm:v1.108.3 \
  "$@" --host 127.0.0.1 --port "$port" --config /app/config.yaml --num_workers "$workers"
