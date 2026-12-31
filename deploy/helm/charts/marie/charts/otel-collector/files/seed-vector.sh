#!/bin/sh
# Only the installer writes to the shared configuration. The runtime mounts it read-only.
set -eu
for file in vector-traces.yaml vector-scoped.yaml; do
    if [ -L "/config/$file" ]; then echo "Refusing symbolic link: $file" >&2; exit 1; fi
    if [ ! -e "/config/$file" ]; then
        temp=$(mktemp /config/.vector-XXXXXXXX)
        trap 'rm -f "$temp"' EXIT
        cat "/defaults/$file" > "$temp"
        chmod 0640 "$temp"
        chown --reference=/config "$temp"
        ln "$temp" "/config/$file"
        rm "$temp"
        trap - EXIT
    fi
    test -f "/config/$file" && test -s "/config/$file" || exit 1
done

# An old diagnostics-only listener on the same port would misroute application spans.
if grep -Eq '^  (diagnostics|studio|worker):' /config/vector-traces.yaml /config/vector-scoped.yaml; then
    echo "Old Vector inputs detected. Merge the shared collector source and both sinks from /defaults into /config before restarting." >&2
    exit 1
fi
