---
title: Receive a document from S3
sidebar_position: 4
---

# Receive a document from S3

Upload one PDF to a disposable bucket and inspect the run request that Marie creates for it. A second evaluation reads the same object at the cursor boundary. Comparing the two requests shows what the target workflow receives and how the sensor identifies the occurrence.

## Start an isolated bucket

From the Marie AI checkout, activate the project Python environment with boto3, Pillow and the sensor dependencies installed. Run these commands in one Bash session with Docker and curl available. MinIO uses a temporary in-memory data volume, a loopback port and credentials generated for this session.

```bash
source .venv/bin/activate
export MINIO_ROOT_USER="intake-$(python -c 'import uuid; print(uuid.uuid4().hex[:12])')"
export MINIO_ROOT_PASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
intake_container=$(docker run --rm -d --tmpfs /data \
  -p 127.0.0.1::9000 -e MINIO_ROOT_USER -e MINIO_ROOT_PASSWORD \
  minio/minio@sha256:064117214caceaa8d8a90ef7caa58f2b2aeb316b5156afe9ee8da5b4d83e12c8 \
  server /data)
export INTAKE_ENDPOINT="http://$(docker port "$intake_container" 9000/tcp)"
curl -fsS --retry 15 --retry-all-errors --retry-delay 1 \
  "$INTAKE_ENDPOINT/minio/health/ready"
```

## Observe the same PDF twice

Run this block in the same Bash session. The sensor filters on the `incoming/` prefix and the filename glob `*.pdf`. With an empty cursor, matching objects already present are eligible. Individual-file mode issues one request per matching object selected in that tick.

```bash
python - <<'PY'
import asyncio
import io
import os

import boto3
from PIL import Image, ImageDraw

from marie.sensors.context import SensorEvaluationContext
from marie.sensors.definitions.data_sink.s3_sensor import S3DataSinkSensor
from marie.sensors.types import SensorType

bucket = "marie-intake-demo"
key = "incoming/Invoice 001.pdf"
client_options = {
    "endpoint_url": os.environ["INTAKE_ENDPOINT"],
    "aws_access_key_id": os.environ["MINIO_ROOT_USER"],
    "aws_secret_access_key": os.environ["MINIO_ROOT_PASSWORD"],
}
client = boto3.client("s3", region_name="us-east-1", **client_options)
client.create_bucket(Bucket=bucket)
page = Image.new("RGB", (240, 90), "white")
ImageDraw.Draw(page).text((12, 20), "Intake example - Invoice 001", fill="black")
document = io.BytesIO()
page.save(document, "PDF")
client.put_object(Bucket=bucket, Key=key, Body=document.getvalue(),
                  ContentType="application/pdf")
client.put_object(Bucket=bucket, Key="incoming/readme.txt", Body=b"ignore")

sensor = S3DataSinkSensor({
    "id": "invoice-intake", "name": "Invoice intake",
    "target_job_name": "invoice-example",
    "config": {
        "provider": "s3", "subtype": "s3", "bucket": bucket,
        "prefix": "incoming/", "file_patterns": ["*.pdf"],
        "batch_mode": False, **client_options,
    },
})
sensor.validate_config()

async def observe():
    context = SensorEvaluationContext(
        sensor.sensor_id, sensor.name, SensorType.DATA_SINK
    )
    first = await sensor.evaluate(context)
    request, = first.run_requests
    assert request.run_config["uri"] == "s3://marie-intake-demo/incoming/Invoice%20001.pdf"
    assert request.run_config["size"] == len(document.getvalue())
    context.cursor = first.cursor
    second = await sensor.evaluate(context)
    repeat, = second.run_requests
    assert repeat.run_key == request.run_key and second.cursor == first.cursor
    print(request.job_name, request.run_config, request.run_key)
    print("Second observation has the same run key:", repeat.run_key == request.run_key)

asyncio.run(observe())
PY
```

The output identifies the target `invoice-example`, the raw `key` with a space, the percent-encoded `uri`, `provider`, `bucket`, byte `size`, `etag` and UTC `last_modified`. The `.txt` file produces no request. When finished, release the temporary bucket and credentials.

```bash
docker stop "$intake_container"
unset INTAKE_ENDPOINT MINIO_ROOT_USER MINIO_ROOT_PASSWORD
```

## Follow the request into a deployed workflow

The local example ends at the evaluator. In a deployment, bind the data sink to a configured target, enable the sensor and allow its worker to complete two evaluations. For a Forge-managed S3 connection, use the enabled connection and its fabric. Its run request places the URI at `run_config.remote_source.uri` beside `remote_source.storage_ref`. With system storage the URI remains at `run_config.uri`. Both storage-reference modes carry `fabric_group_id`.

In individual-file mode the run key contains the sensor ID, raw object key and modification timestamp. The evaluator includes objects equal to the saved timestamp in its next listing so another object at the same timestamp is eligible. On a repeated observation, the worker looks up the existing scheduler receipt for this sensor and run key. Two successful ticks can therefore reference one submitted DAG. Inspect a sensor by its database UUID in `psql`.

```sql
\prompt 'Sensor UUID: ' sensor_id
SELECT started_at, status, run_ids, cursor
FROM marie_scheduler.sensor_tick
WHERE sensor_id = :'sensor_id'::uuid ORDER BY started_at DESC LIMIT 2;

SELECT run_key, job_id AS submitted_dag_id
FROM marie_scheduler.sensor_run_key
WHERE sensor_id = :'sensor_id'::uuid ORDER BY created_at DESC LIMIT 5;
```

In a disposable PostgreSQL run with the same PDF, the worker recorded two successful ticks with the same URI and run ID. The controlled target planner produced one DAG and the sensor stored one receipt. To verify processing in your deployment, open the DAG for that receipt and check the target job's terminal state and output. [Job Management](../getting-started/job-management/index.md) Retention of sensor run keys bounds how long that lookup can reuse a receipt.

An overwrite observed with a later modification timestamp has a new key. Two versions of an object reported with the same key and timestamp share the same occurrence identity, even if their ETags differ. The per-tick limit applies before deduplication. If as many objects as the limit share the boundary timestamp, repeated selection of the same files can prevent the cursor from advancing. Size the limit for the expected burst per prefix or partition intake across narrower prefixes.
