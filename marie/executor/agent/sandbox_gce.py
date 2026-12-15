"""Private, one-attempt Compute Engine allocations with zonal operation recovery."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import math
import re
import ssl
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field

from deploy.marie_sandbox.gce import channel
from marie.executor.agent.sandbox_contracts import (
    GCE_DELETE_SUFFIXES,
    AttemptDeployment,
    Claim,
    Digest,
    GCEProfile,
    gce_request_ids,
)
from marie.executor.agent.sandbox_provider import Allocation, Observation, ToolDispatch

_NAME = r'^[a-z][a-z0-9-]{0,61}[a-z0-9]$'


class GCEConfig(BaseModel):
    """Trusted, content-addressed configuration outside task parameters."""

    model_config = ConfigDict(frozen=True, extra='forbid')
    project: str = Field(pattern=_NAME)
    zone: str = Field(pattern=r'^[a-z0-9-]+[0-9]-[a-z]$')
    subnet: str = Field(pattern=_NAME)
    machine_type: str = Field(pattern=r'^t2a-standard-(1|2|4|8|16|32|48)$')
    image: str = Field(pattern=_NAME)
    image_id: str = Field(pattern=r'^[1-9][0-9]{0,19}$')
    release_digest: Digest
    startup_seconds: int = Field(strict=True, ge=1, lt=300)
    network_tag: str = Field(pattern=_NAME)

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(
                self.model_dump(), sort_keys=True, separators=(',', ':')
            ).encode()
        ).hexdigest()

    @property
    def subnet_path(self) -> str:
        return f'projects/{self.project}/regions/{self.zone.rsplit("-", 1)[0]}/subnetworks/{self.subnet}'


class _InsertRejected(RuntimeError):
    pass


class ComputeAPI:
    def __init__(self, config: GCEConfig) -> None:
        self.url = f'https://compute.googleapis.com/compute/v1/projects/{config.project}/zones/{config.zone}/'

    def _request(
        self, method: str, path: str, params: dict, body: dict | None
    ) -> dict | None:
        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        credentials, _ = google.auth.default(
            scopes=['https://www.googleapis.com/auth/compute']
        )
        with AuthorizedSession(credentials) as client:
            with client.request(
                method,
                self.url + path,
                params=params,
                json=body,
                timeout=5,
                allow_redirects=False,
            ) as reply:
                if reply.status_code == 404 and method == 'GET':
                    return None
                if method == 'POST' and reply.status_code in (400, 401, 403, 429):
                    raise _InsertRejected('Compute insert rejected')
                if reply.status_code not in (200, 201):
                    raise OSError('Compute request failed')
                return reply.json()

    async def request(
        self, method: str, path: str, *, body: dict | None = None, **params: str
    ) -> dict | None:
        return await asyncio.to_thread(self._request, method, path, params, body)


class GCEProvider:
    def __init__(
        self,
        deployment: AttemptDeployment,
        profile: GCEConfig,
        *,
        api: ComputeAPI | None = None,
    ) -> None:
        if (
            not isinstance(deployment, AttemptDeployment)
            or not isinstance(deployment.runtime, GCEProfile)
            or deployment.runtime.profile_digest != profile.digest
            or deployment.image_digest != profile.release_digest
        ):
            raise ValueError('Unapproved GCE release')
        self.deployment = deployment
        self.profile = profile
        self.api = api or ComputeAPI(profile)
        self._channels: dict[str, tuple[ssl.SSLContext, dict, str]] = {}

    @classmethod
    def from_directory(
        cls, deployment: AttemptDeployment, directory: Path
    ) -> GCEProvider:
        if not isinstance(deployment.runtime, GCEProfile):
            raise ValueError('Expected Compute Engine deployment')
        path = directory / f'{deployment.runtime.profile}.json'
        return cls(deployment, GCEConfig.model_validate_json(path.read_bytes()))

    async def available(self) -> bool:
        return self.deployment.timeout_seconds > self.profile.startup_seconds

    def _intent(self, item: Allocation) -> dict:
        if (
            item.binding.runtime != self.deployment.runtime
            or item.binding.image_digest != self.profile.release_digest
            or Claim.bind(item.claim.claim_input, item.binding) != item.claim
        ):
            raise ValueError('Unapproved GCE allocation')
        attempt = item.claim.handle.attempt_id
        insert, delete = gce_request_ids(attempt)
        return dict(
            gce_project=self.profile.project,
            gce_zone=self.profile.zone,
            gce_image_id=self.profile.image_id,
            gce_name='marie-' + attempt.hex,
            gce_owner=item.claim.binding_digest[:48],
            insert_uuid=str(insert),
            delete_uuid=str(delete),
            invoke_deadline=item.deadline.astimezone(UTC).isoformat(),
            release_digest=item.binding.image_digest,
        )

    def _data(self, item: Allocation) -> dict:
        if any(item.provider_data.get(k) != v for k, v in self._intent(item).items()):
            raise ValueError('Inconsistent GCE intent')
        return item.provider_data

    def _body(self, item: Allocation, boot: dict) -> dict:
        data = self._data(item)
        cfg = self.profile
        labels = {
            'marie-owner': data['gce_owner'],
            'marie-attempt': item.claim.handle.attempt_id.hex,
        }
        return dict(
            name=data['gce_name'],
            labels=labels,
            machineType=f'zones/{cfg.zone}/machineTypes/{cfg.machine_type}',
            serviceAccounts=[],
            networkInterfaces=[{'subnetwork': cfg.subnet_path}],
            tags={'items': [cfg.network_tag]},
            disks=[
                dict(
                    boot=True,
                    autoDelete=True,
                    initializeParams=dict(
                        diskName=data['gce_name'],
                        sourceImage='global/images/' + cfg.image,
                        labels=labels,
                    ),
                )
            ],
            scheduling=dict(
                automaticRestart=False,
                instanceTerminationAction='DELETE',
                maxRunDuration={
                    'seconds': str(
                        max(
                            30,
                            math.ceil(
                                (item.deadline - datetime.now(UTC)).total_seconds()
                            ),
                        )
                    )
                },
            ),
            metadata={
                'items': [
                    {'key': 'enable-guest-attributes', 'value': 'TRUE'},
                    {'key': 'block-project-ssh-keys', 'value': 'TRUE'},
                    {
                        'key': 'marie-boot',
                        'value': json.dumps(boot, separators=(',', ':')),
                    },
                ]
            },
        )

    async def _operation(
        self,
        item: Allocation,
        kind: str,
        reply: dict | None = None,
        *,
        suffix: str = '',
    ) -> dict | None:
        data = self._data(item)
        operation = kind + '_operation' + suffix
        request_id = data[kind + '_uuid' + suffix]
        if reply is None:
            if operation in data:
                reply = await self.api.request('GET', 'operations/' + data[operation])
            else:
                # Reconcile a lost reply without replaying insert, even after a crash.
                listing = await self.api.request(
                    'GET', 'operations', filter=f'clientOperationId = "{request_id}"'
                )
                if listing is None or listing.get('nextPageToken'):
                    raise ValueError('Incomplete Compute operation list')
                matches = listing.get('items', [])
                if len(matches) > 1:
                    raise ValueError('Ambiguous Compute operation')
                if not matches:
                    return None
                reply = matches[0]
        if not reply:
            return None
        if (
            reply.get('clientOperationId') != request_id
            or reply.get('operationType') != kind
            or not reply.get('targetLink', '').endswith(
                '/instances/' + data['gce_name']
            )
            or not re.fullmatch(r'[a-z][a-z0-9-]{0,255}', reply['name'])
            or data.get(operation, reply['name']) != reply['name']
        ):
            raise ValueError('Foreign Compute operation')
        if operation not in data:
            await item.remember({operation: reply['name']})
        if reply['status'] != 'DONE':
            return None
        if 'error' in reply:
            errors = reply['error']['errors']
            if not errors:
                raise ValueError('Missing Compute error code')
            code = errors[0]['code']
            if kind == 'delete':
                # Only retry a definite failure on the pinned instance.
                if str(reply.get('targetId')) != data['instance_id']:
                    raise ValueError('Foreign delete operation')
                retry = all(error.get('code') == 'INTERNAL_ERROR' for error in errors)
                await item.remember(
                    {
                        'delete_error' + suffix: 'INTERNAL_ERROR'
                        if retry
                        else 'PROVIDER_ERROR'
                    }
                )
                return reply
            if code not in (
                'QUOTA_EXCEEDED',
                'ZONE_RESOURCE_POOL_EXHAUSTED',
                'RESOURCE_ALREADY_EXISTS',
            ):
                code = 'PROVIDER_ERROR'
            await item.remember({'gce_error': code})
        else:
            identity = str(reply.get('targetId', ''))
            if (
                not re.fullmatch('[1-9][0-9]{0,19}', identity)
                or data.get('instance_id', identity) != identity
            ):
                raise ValueError('Compute operation identity mismatch')
            if 'instance_id' not in data:
                await item.remember({'instance_id': identity})
        if kind == 'insert' and not data.get('settled'):
            await item.remember({'settled': True})
        return reply

    async def _inventory(self, item: Allocation) -> tuple[dict | None, dict | None]:
        data = self._data(item)
        name = data['gce_name']
        vm, disk = await asyncio.gather(
            self.api.request('GET', 'instances/' + name),
            self.api.request('GET', 'disks/' + name),
        )
        for resource in (vm, disk):
            if resource is not None and (
                resource.get('name') != name
                or resource.get('labels', {}).get('marie-owner') != data['gce_owner']
                or resource.get('labels', {}).get('marie-attempt')
                != item.claim.handle.attempt_id.hex
            ):
                raise ValueError('Foreign Compute resource')
        if vm is not None:
            if vm['id'] != data.get('instance_id'):
                raise ValueError('Reused instance name')
            # DELETE auto-removes every attached auto-delete disk. Refuse even
            # an owned VM if its boot disk changed or another disk appeared.
            (attached,) = vm['disks']
            if (
                not attached['autoDelete']
                or not attached['boot']
                or not attached['source'].endswith('/disks/' + name)
            ):
                raise ValueError('Unexpected Compute boot disk')
        if disk is not None:
            if (
                disk['sourceImageId'] != self.profile.image_id
                or not re.fullmatch('[1-9][0-9]{0,19}', disk['id'])
                or data.get('disk_id', disk['id']) != disk['id']
            ):
                raise ValueError('Reused disk name or image substitution')
            if 'disk_id' not in data:
                await item.remember({'disk_id': disk['id']})
        return vm, disk

    def _address(self, vm: dict) -> str:
        (interface,) = vm['networkInterfaces']
        address = ipaddress.IPv4Address(interface['networkIP'])
        if (
            vm.get('serviceAccounts')
            or interface.get('accessConfigs')
            or interface.get('ipv6AccessConfigs')
            or not interface['subnetwork'].endswith('/' + self.profile.subnet_path)
            or vm['tags']['items'] != [self.profile.network_tag]
            or not vm['machineType'].endswith(
                '/machineTypes/' + self.profile.machine_type
            )
            or not address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_unspecified
            or vm['scheduling'].get('instanceTerminationAction') != 'DELETE'
            or vm['scheduling'].get('automaticRestart')
            or not 30 <= int(vm['scheduling']['maxRunDuration']['seconds']) <= 300
        ):
            raise ValueError('Unexpected Compute guest configuration')
        return str(address)

    async def _certificate(self, name: str) -> str | None:
        result = await self.api.request(
            'GET', f'instances/{name}/getGuestAttributes', queryPath='marie/tls'
        )
        if not result:
            return None
        entries = result.get('queryValue', {}).get('items', [])
        if not entries:
            return None
        (entry,) = entries
        if entry.get('namespace') != 'marie' or entry.get('key') != 'tls':
            raise ValueError('Unexpected guest attribute')
        return entry['value']

    async def start(self, allocation: Allocation) -> None:
        if (
            allocation.binding.target not in self.deployment.bindings
            or 'insert_uuid' in allocation.provider_data
        ):
            raise ValueError('GCE attempt is not launchable')
        remaining = (allocation.deadline - datetime.now(UTC)).total_seconds()
        if remaining <= self.profile.startup_seconds:
            raise TimeoutError('GCE startup exceeds remaining deadline')
        pair = channel.certificate()
        boot = dict(
            attempt=str(allocation.claim.handle.attempt_id),
            binding=allocation.binding.model_dump(mode='json'),
            expires=allocation.deadline.timestamp(),
            controller=pair[1],
        )
        async with asyncio.timeout(remaining):
            await allocation.remember(self._intent(allocation))
            data = self._data(allocation)
            try:
                reply = await self.api.request(
                    'POST',
                    'instances',
                    body=self._body(allocation, boot),
                    requestId=data['insert_uuid'],
                )
            except _InsertRejected:
                await allocation.remember(
                    {'gce_error': 'INSERT_REJECTED', 'settled': True}
                )
                raise
            except OSError:
                reply = None
            while not data.get('settled'):
                op = await self._operation(allocation, 'insert', reply)
                if op is None:
                    reply = None
                    await asyncio.sleep(1)
            if 'gce_error' in data:
                raise RuntimeError('Compute insert failed')
            while True:
                vm, disk = await self._inventory(allocation)
                if vm and disk and vm['status'] == 'RUNNING':
                    address = self._address(vm)
                    cert = await self._certificate(vm['name'])
                    if cert:
                        pin = channel.pin(cert, data.get('guest_pin'))
                        await allocation.remember({'guest_pin': pin})
                        vm, disk = await self._inventory(allocation)
                        if (
                            not vm
                            or not disk
                            or vm['status'] != 'RUNNING'
                            or self._address(vm) != address
                        ):
                            raise ValueError(
                                'Compute identity changed during bootstrap'
                            )
                        self._channels[vm['name']] = (
                            channel.context(pair, cert),
                            boot,
                            address,
                        )
                        return
                await asyncio.sleep(1)

    async def invoke(
        self,
        allocation: Allocation,
        payload: bytes,
        *,
        tool_dispatch: ToolDispatch | None = None,
    ) -> bytes:
        if tool_dispatch is not None:
            raise ValueError('This provider does not support repository tools')
        data = self._data(allocation)
        ctx, boot, address = self._channels.pop(data['gce_name'])
        async with asyncio.timeout(
            (allocation.deadline - datetime.now(UTC)).total_seconds()
        ):
            cert = await self._certificate(data['gce_name'])
            if not cert:
                raise ValueError('Guest pin missing')
            channel.pin(cert, data['guest_pin'])
            vm, disk = await self._inventory(allocation)
            if (
                not vm
                or not disk
                or vm['status'] != 'RUNNING'
                or self._address(vm) != address
            ):
                raise ValueError('Guest changed before invocation')
            return await asyncio.to_thread(
                channel.exchange, address, ctx, boot, data['instance_id'], payload
            )

    async def inspect(self, allocation: Allocation) -> Observation:
        try:
            data = self._data(allocation)
            if not data.get('settled') and not await self._operation(
                allocation, 'insert'
            ):
                return Observation.UNKNOWN
            vm, disk = await self._inventory(allocation)
            if vm and disk:
                return (
                    Observation.LIVE
                    if vm['status'] == 'RUNNING'
                    else Observation.STARTING
                )
            if disk or vm or data.get('delete_started'):
                return Observation.UNKNOWN
            return Observation.ABSENT
        except (OSError, ValueError, KeyError):
            return Observation.UNKNOWN

    async def dispose(self, allocation: Allocation) -> Observation:
        try:
            if 'insert_uuid' not in allocation.provider_data:
                return Observation.DISPOSED
            data = self._data(allocation)
            name = data['gce_name']
            self._channels.pop(name, None)
            if not data.get('settled') and not await self._operation(
                allocation, 'insert'
            ):
                return Observation.UNKNOWN
            vm, disk = await self._inventory(allocation)
            if vm is None and disk is None:
                return Observation.DISPOSED
            if vm is None or disk is None:
                return Observation.UNKNOWN
            # Each failed operation stays immutable. A later cleanup pass checks
            # the VM and disk again before recording a new request identity.
            for generation, suffix in enumerate(GCE_DELETE_SUFFIXES):
                started = 'delete_started' + suffix
                operation = 'delete_operation' + suffix
                error = 'delete_error' + suffix
                request_key = 'delete_uuid' + suffix
                request_id = data['delete_uuid']
                if generation:
                    request_id = str(uuid5(UUID(request_id), str(generation)))
                if data.get(started):
                    if data.get(request_key) != request_id:
                        return Observation.UNKNOWN
                    if error in data:
                        if operation not in data or data[error] != 'INTERNAL_ERROR':
                            return Observation.UNKNOWN
                        continue
                    reply = await self._operation(allocation, 'delete', suffix=suffix)
                    if operation in data:
                        break
                    # A crash before DELETE can leave only intent. Reuse its UUID.
                    vm, disk = await self._inventory(allocation)
                    if not vm or not disk:
                        return Observation.UNKNOWN
                elif operation in data or error in data:
                    return Observation.UNKNOWN
                else:
                    await allocation.remember({started: True, request_key: request_id})
                result = await self.api.request(
                    'DELETE', 'instances/' + name, requestId=request_id
                )
                reply = await self._operation(
                    allocation, 'delete', result, suffix=suffix
                )
                break
            else:
                return Observation.UNKNOWN
            if not reply or 'error' in reply:
                return Observation.UNKNOWN
            vm, disk = await self._inventory(allocation)
            if vm is None and disk is None:
                return Observation.DISPOSED
        except (OSError, ValueError, KeyError):
            return Observation.UNKNOWN
        return Observation.UNKNOWN
