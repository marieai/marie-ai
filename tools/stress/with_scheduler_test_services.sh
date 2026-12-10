#!/usr/bin/env bash
# Run a command against a fresh, disposable scheduler PostgreSQL and etcd pair.
set -euo pipefail

if (( $# == 0 )); then
    echo "Usage: $0 command [args...]" >&2
    exit 2
fi

run_id=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')
label="com.marieai.scheduler-test-run=$run_id"
network="marie-scheduler-$run_id"
postgres="$network-postgres"
etcd="$network-etcd"
command_pid=
etcd_data_dir=
if [[ -n ${MARIE_SCHEDULER_SCALE_SERVICE_RECEIPT:-} ]]; then
    printf '%s\n' "$run_id" > "$MARIE_SCHEDULER_SCALE_SERVICE_RECEIPT"
fi

cleanup() {
    local status=$? containers networks containers_removed=0
    trap - EXIT
    trap '' INT TERM HUP
    if [[ -n $command_pid ]]; then
        kill -TERM -- "-$command_pid" 2>/dev/null || true
        local deadline=$((SECONDS + 8))
        while kill -0 -- "-$command_pid" 2>/dev/null && (( SECONDS < deadline )); do
            sleep 0.1
        done
        kill -KILL -- "-$command_pid" 2>/dev/null || true
    fi
    if containers=$(docker ps -aq --filter "label=$label") &&
        { [[ -z $containers ]] || docker rm --force --volumes $containers >/dev/null; }; then
        containers_removed=1
    else
        status=1
    fi
    if [[ -n $etcd_data_dir ]]; then
        if (( containers_removed )); then
            rm -rf -- "$etcd_data_dir" || status=1
        else
            printf 'Retained etcd data after container cleanup failed: %s\n' "$etcd_data_dir" >&2
        fi
    fi
    networks=$(docker network ls -q --filter "label=$label")
    if [[ -n $networks ]]; then
        docker network rm $networks >/dev/null || status=1
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

docker network create --label "$label" "$network" >/dev/null
common=(--detach --network "$network" --label "$label")
etcd_storage=()
if [[ -n ${MARIE_SCHEDULER_TEST_ETCD_STORAGE_DIR:-} ]]; then
    storage_parent=$(realpath -e -- "$MARIE_SCHEDULER_TEST_ETCD_STORAGE_DIR")
    etcd_data_dir=$(mktemp -d -- "$storage_parent/marie-etcd-$run_id-XXXXXXXX")
    etcd_storage=(--user "$(id -u):$(id -g)" --volume "$etcd_data_dir:/var/lib/etcd/data")
fi
pg_preload=pg_cron
pg_options=()
if [[ ${MARIE_SCHEDULER_SCALE_PROFILE_SQL:-} == 1 ]]; then
    pg_preload+=,pg_stat_statements
    pg_options=(-c pg_stat_statements.track=all)
fi
docker run "${common[@]}" --name "$postgres" --publish 127.0.0.1::5432 \
    --shm-size 512m --tmpfs /data:size=1m --user postgres --entrypoint sh \
    marieai/postgres-documentdb:17-1.2.0 -ec '
        initdb --no-sync --encoding=UTF8 --locale=C --auth=trust -D /tmp/pgdata
        echo "host all postgres samenet trust" >> /tmp/pgdata/pg_hba.conf
        exec postgres -D /tmp/pgdata -k /tmp -h "*" \
            -c cron.database_name=postgres -c max_connections=400 "$@"
    ' sh -c "shared_preload_libraries=$pg_preload" "${pg_options[@]}" >/dev/null

# etcd advertises its published port so membership discovery also reaches this run.
etcd_port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
docker run "${common[@]}" "${etcd_storage[@]}" --name "$etcd" --publish "127.0.0.1:$etcd_port:2379" \
    quay.io/coreos/etcd:v3.6.1 /usr/local/bin/etcd \
    --data-dir=/var/lib/etcd/data --listen-client-urls=http://0.0.0.0:2379 \
    --advertise-client-urls="http://127.0.0.1:$etcd_port" >/dev/null

wait_ready() {
    local container=$1 deadline=$((SECONDS + 60))
    shift
    until docker exec "$container" "$@" >/dev/null 2>&1; do
        if (( SECONDS >= deadline )) || [[ $(docker inspect -f '{{.State.Running}}' "$container") != true ]]; then
            docker logs --tail 30 "$container" >&2
            echo "$container failed its readiness check" >&2
            return 1
        fi
        sleep 0.25
    done
}
wait_ready "$postgres" pg_isready -h /tmp -U postgres
docker exec "$postgres" psql -Xq -h /tmp -U postgres -d postgres -v ON_ERROR_STOP=1 \
    -c 'CREATE EXTENSION vector; CREATE EXTENSION pg_trgm; CREATE EXTENSION pg_cron;'
wait_ready "$etcd" /usr/local/bin/etcdctl --endpoints=http://127.0.0.1:2379 endpoint health

pg_address=$(docker port "$postgres" 5432/tcp)
export MARIE_SCHEDULER_SQL_TEST_POSTGRES_PORT=${pg_address##*:}
export MARIE_SUSPENSION_HA_ETCD_PORT=$etcd_port
echo "Scheduler test run $run_id uses PostgreSQL on $pg_address and etcd on 127.0.0.1:$etcd_port" >&2

# A separate process group lets TERM reach worker processes when the wrapper is stopped.
set -m
"$@" <&0 &
command_pid=$!
status=0
wait "$command_pid" || status=$?
exit "$status"
