#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
docker run --rm --network none --entrypoint node \
  -v "$PWD/deploy/helm/charts/marie/charts/hyperdx/files/system-webhook.cjs:/etc/hyperdx/system-webhook.cjs:ro" \
  -v "$PWD/config/clickstack/test-system-webhook.cjs:/tmp/test.cjs:ro" \
  -e NODE_OPTIONS=--require=/etc/hyperdx/system-webhook.cjs \
  -e MARIE_ALERT_CALLBACK_URL=http://marie-studio:3500/api/alert-callbacks \
  docker.hyperdx.io/hyperdx/hyperdx:2.49.0 /tmp/test.cjs check-alerts
