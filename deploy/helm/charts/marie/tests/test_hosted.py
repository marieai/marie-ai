from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parents[1]
RELEASE = 'm3-abc123'
PREFIX = RELEASE + '-marie-sandbox-'


def hosted(phase: str = 'infrastructure') -> dict:
    values = yaml.safe_load((CHART / 'values-sandbox-mock.yaml').read_text())
    values['global'] = {
        'hosted': {
            'enabled': True,
            'adminSecret': PREFIX + 'admin',
            'environment': 'test-child',
            'operation': 'test-create',
            'generation': 1,
            'fingerprint': 'a' * 64,
        },
        'lifecycle': {'managed': True, 'phase': phase},
        'clickhouse': {'existingSecret': PREFIX + 'clickhouse'},
    }
    # Even an inherited Argo overlay must not own a Flux tenant's namespace.
    values['sandbox'] = {'enabled': True, 'secrets': {'enabled': True}}
    for service, suffix in (
        ('postgresql', 'db'),
        ('valkey', 'valkey'),
        ('rabbitmq', 'rabbitmq'),
        ('minio', 'storage'),
    ):
        auth = {'existingSecret': PREFIX + suffix}
        if service == 'valkey':
            auth['enabled'] = True
        values['global'][service] = {'auth': auth.copy()}
        values[service] = {'auth': auth}
    values['postgresql']['databaseInit'] = {'enabled': True, 'databases': ['postgres']}
    values['gitea'] = {
        'config': {'existingSecret': PREFIX + 'gitea', 'installLock': True},
        'ingress': {'enabled': True, 'hosts': [{'host': 'git.example.test'}]},
    }
    values['minio']['provisioning'] = {'image': {'digest': 'sha256:' + 'f' * 64}}
    for index, service in enumerate(
        (
            'server',
            'etcd',
            'gitea',
            'hyperdx',
            'minio',
            'clickhouse',
            'otel-collector',
            'postgresql',
            'rabbitmq',
            'valkey',
        )
    ):
        values.setdefault(service, {}).update(
            {'enabled': True, 'image': {'digest': 'sha256:' + str(index) * 64}}
        )
    values['executor']['pools'][0]['image'] = {'digest': 'sha256:' + 'e' * 64}
    return values


def render(values: dict) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['helm', 'template', RELEASE, str(CHART), '-n', 'pilot-slot-07', '-f', '-'],
        input=yaml.safe_dump(values),
        capture_output=True,
        text=True,
        timeout=30,
    )


class HostedChartTest(unittest.TestCase):
    def manifests(self, values: dict) -> list[dict]:
        result = render(values)
        self.assertEqual(result.returncode, 0, result.stderr)
        return [d for d in yaml.safe_load_all(result.stdout) if d]

    def test_quota_is_one_positive_decimal_string(self) -> None:
        for quota in ('536870912', '4294967296'):
            docs = self.manifests({'etcd': {'quotaBackendBytes': quota}})
            etcd = next(
                d
                for d in docs
                if d['kind'] == 'StatefulSet'
                and d['metadata']['name'] == RELEASE + '-etcd'
            )
            args = etcd['spec']['template']['spec']['containers'][0]['args']
            self.assertEqual(
                [a for a in args if a.startswith('--quota-backend-bytes')],
                ['--quota-backend-bytes=' + quota],
            )
        for invalid in (
            536870912,
            '0',
            '1e9',
            ' 536870912',
            '0123',
            '9223372036854775808',
        ):
            with self.subTest(invalid=invalid):
                result = render({'etcd': {'quotaBackendBytes': invalid}})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('quotaBackendBytes', result.stderr)

    def test_only_first_install_runs_writers(self) -> None:
        for phase, jobs in (
            ('infrastructure', ['clickhouse-otel-schema', 'minio-provision']),
            ('migrating', ['postgresql-database-init', 'server-runtime-init']),
            ('active', []),
            ('suspended', []),
        ):
            with self.subTest(phase=phase):
                docs = self.manifests(hosted(phase))
                kinds = {d['kind'] for d in docs}
                self.assertFalse(
                    kinds
                    & {
                        'Secret',
                        'ExternalSecret',
                        'Namespace',
                        'NetworkPolicy',
                        'ResourceQuota',
                        'LimitRange',
                    }
                )
                self.assertEqual('Ingress' in kinds, phase == 'active')
                self.assertCountEqual(
                    [d['metadata']['name'] for d in docs if d['kind'] == 'Job'],
                    [RELEASE + '-' + suffix for suffix in jobs],
                )

    def test_all_pods_include_restricted_settings_and_pinned_images(self) -> None:
        for phase in ('infrastructure', 'migrating'):
            for d in self.manifests(hosted(phase)):
                if d['kind'] not in ('StatefulSet', 'Deployment', 'Job'):
                    continue
                pod = d['spec']['template']['spec']
                with self.subTest(name=d['metadata']['name']):
                    self.assertIs(pod.get('automountServiceAccountToken'), False)
                    if pod['containers'][0]['name'] in ('server', 'executor'):
                        self.assertEqual(
                            pod['initContainers'][0]['name'], 'wait-for-platform'
                        )
                        self.assertEqual(
                            pod['initContainers'][0]['image'],
                            pod['containers'][0]['image'],
                        )
                    pod_security = pod['securityContext']
                    self.assertIs(pod_security['runAsNonRoot'], True)
                    self.assertEqual(
                        pod_security['seccompProfile']['type'], 'RuntimeDefault'
                    )
                    for c in pod.get('initContainers', []) + pod['containers']:
                        self.assertRegex(c['image'], r'^[^@]+@sha256:[a-f0-9]{64}$')
                        security = c['securityContext']
                        self.assertIs(security['allowPrivilegeEscalation'], False)
                        self.assertEqual(security['capabilities']['drop'], ['ALL'])
                        self.assertGreater(
                            security.get('runAsUser', pod_security['runAsUser']), 0
                        )
                        if c['name'] in ('executor', 'server', 'runtime-init'):
                            env = {e['name']: e.get('value') for e in c['env']}
                            self.assertEqual(env.get('HOME'), '/tmp')
                            self.assertEqual(env.get('MARIE_LOG_CONFIG'), 'docker')
                        if c['name'] == 'postgresql':
                            env = {e['name']: e.get('value') for e in c['env']}
                            data = next(
                                m for m in c['volumeMounts'] if m['name'] == 'data'
                            )
                            self.assertEqual(
                                env.get('DATA_PATH'), data['mountPath'] + '/pgdata'
                            )
                        if c['name'] == 'gitea':
                            self.assertEqual(
                                {m['mountPath'] for m in c['volumeMounts']},
                                {'/etc/gitea', '/var/lib/gitea'},
                            )

    def test_projected_keys_reach_their_consumers(self) -> None:
        docs = self.manifests(hosted())
        containers = {
            c['name']: c
            for d in docs
            if d['kind'] in ('StatefulSet', 'Deployment', 'Job')
            for c in d['spec']['template']['spec']['containers']
        }
        for name, variable, purpose, key in (
            ('executor', 'MARIE_GATEWAY_API_KEY', 'admin', 'api_key'),
            ('executor', 'DATABASE_PASSWORD', 'db', 'postgres-password'),
            ('server', 'RABBIT_MQ_PASSWORD', 'rabbitmq', 'rabbitmq-password'),
            ('executor', 'RABBITMQ_PASSWORD', 'rabbitmq', 'rabbitmq-password'),
            ('server', 'S3_SECRET_ACCESS_KEY', 'storage', 'app-password'),
            ('mc', 'MINIO_APP_PASSWORD', 'storage', 'app-password'),
            ('valkey', 'VALKEY_PASSWORD', 'valkey', 'password'),
            ('gitea', 'GITEA__security__SECRET_KEY', 'gitea', 'secret-key'),
            ('hyperdx', 'DOCUMENTDB_PASSWORD', 'db', 'documentdb-password'),
            ('hyperdx', 'CLICKHOUSE_PASSWORD', 'clickhouse', 'hyperdx-password'),
            (
                'otel-collector',
                'CLICKHOUSE_PASSWORD',
                'clickhouse',
                'collector-password',
            ),
            (
                'apply-schema',
                'VECTOR_PLATFORM_CLICKHOUSE_PASSWORD',
                'clickhouse',
                'vector-password',
            ),
            ('clickhouse', 'CLICKHOUSE_PASSWORD', 'clickhouse', 'password'),
            ('apply-schema', 'CLICKHOUSE_PASSWORD', 'clickhouse', 'password'),
            (
                'apply-schema',
                'STUDIO_CLICKHOUSE_PASSWORD',
                'clickhouse',
                'studio-password',
            ),
        ):
            with self.subTest(name=name, variable=variable):
                env = {e['name']: e for e in containers[name]['env']}
                self.assertIn(variable, env)
                self.assertEqual(
                    env[variable]['valueFrom']['secretKeyRef'],
                    {'name': PREFIX + purpose, 'key': key},
                )
        config = {
            k: v for d in docs if d['kind'] == 'ConfigMap' for k, v in d['data'].items()
        }
        self.assertNotIn('marie-password', json.dumps(config))
        self.assertIn('from_env="CLICKHOUSE_PASSWORD"', config['users.xml'])
        self.assertIn(
            'GRANT INSERT ON platform_telemetry.logs', config['collector-roles.sql']
        )
        connection = next(
            e['value']
            for e in containers['hyperdx']['env']
            if e['name'] == 'DEFAULT_CONNECTIONS'
        )
        self.assertEqual(
            json.loads(connection)[0]['password'], '$(CLICKHOUSE_PASSWORD)'
        )

    def test_hyperdx_waits_for_documentdb(self) -> None:
        docs = self.manifests(hosted())
        pod = next(
            d['spec']['template']['spec']
            for d in docs
            if d['kind'] == 'Deployment'
            and d['metadata']['name'] == RELEASE + '-hyperdx'
        )
        init = pod['initContainers'][0]
        self.assertEqual(init['name'], 'wait-for-documentdb')
        self.assertEqual(init['image'], pod['containers'][0]['image'])
        self.assertEqual(init['args'][-2:], [RELEASE + '-postgresql', '27017'])

    def test_runtime_installs_from_infrastructure_before_studio(self) -> None:
        infrastructure = self.manifests(hosted())
        docs = self.manifests(hosted('migrating'))
        jobs = {d['metadata']['name']: d for d in docs if d['kind'] == 'Job'}
        initializer = jobs[RELEASE + '-server-runtime-init']
        annotations = initializer['metadata']['annotations']
        self.assertEqual(annotations['helm.sh/hook'], 'pre-upgrade')
        weight = int(annotations['helm.sh/hook-weight'])
        db_init = jobs[RELEASE + '-postgresql-database-init']
        service = next(
            d
            for d in infrastructure
            if d['kind'] == 'Service'
            and d['metadata']['name'] == RELEASE + '-postgresql'
        )
        selector = service['spec']['selector']
        labels = db_init['spec']['template']['metadata']['labels']
        self.assertFalse(selector.items() <= labels.items())
        self.assertGreater(
            weight, int(db_init['metadata']['annotations']['helm.sh/hook-weight'])
        )
        self.assertLess(weight, 0)
        pod = initializer['spec']['template']['spec']
        wait = pod['initContainers'][0]
        self.assertEqual(wait['name'], 'wait-for-platform')
        self.assertEqual(wait['image'], pod['containers'][0]['image'])
        self.assertIn("('postgresql', 5432)", wait['args'][0])
        sql = pod['volumes'][0]['configMap']
        bundle = next(
            d
            for d in infrastructure
            if d['kind'] == 'ConfigMap' and d['metadata']['name'] == sql['name']
        )
        self.assertEqual({item['key'] for item in sql['items']}, set(bundle['data']))
        server = next(
            d
            for d in infrastructure
            if d['kind'] == 'Deployment'
            and d['metadata']['name'] == RELEASE + '-server'
        )
        c = pod['containers'][0]
        self.assertEqual(
            c['image'], server['spec']['template']['spec']['containers'][0]['image']
        )
        compile(c['args'][0], 'runtime-hook', 'exec')
        env = {e['name']: e for e in c['env']}
        self.assertEqual(env['M3_OPERATION']['value'], 'test-create')
        self.assertEqual(env['M3_GENERATION']['value'], '1')
        self.assertEqual(
            env['PGPASSWORD']['valueFrom']['secretKeyRef'],
            {'name': PREFIX + 'db', 'key': 'postgres-password'},
        )

    def test_invalid_runtime_binding_fails_closed(self) -> None:
        for key, bad in (
            ('environment', ''),
            ('operation', 'a/b'),
            ('generation', 0),
            ('generation', 1.5),
            ('fingerprint', 'unsigned'),
        ):
            with self.subTest(key=key):
                values = hosted('migrating')
                values['global']['hosted'][key] = bad
                self.assertNotEqual(render(values).returncode, 0)

    def test_missing_or_conflicting_secrets_block_render(self) -> None:
        for service in ('postgresql', 'rabbitmq', 'minio', 'valkey'):
            with self.subTest(service=service):
                values = hosted()
                values[service]['auth']['existingSecret'] = ''
                self.assertNotEqual(render(values).returncode, 0)
        values = hosted()
        values['global']['rabbitmq']['auth']['existingSecret'] = 'another-release'
        self.assertNotEqual(render(values).returncode, 0)
        values = hosted()
        values['clickhouse']['config'] = {'defaultPassword': 'synthetic-marker'}
        result = render(values)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('synthetic-marker', result.stderr)


if __name__ == '__main__':
    unittest.main()
