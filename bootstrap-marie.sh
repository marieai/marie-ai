#!/usr/bin/env bash
# Compatibility entry point for existing installations and Vagrant guest links.
root=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
exec "$root/deploy/bootstrap/bootstrap-marie.sh" "$@"
