"""Check the gateway's deployment maps against actual etcd prefix events."""

import asyncio
import os
from unittest.mock import Mock
from uuid import uuid4

import pytest

from marie.serve.discovery.etcd_client import EtcdClient
from marie.serve.discovery.resolver import EtcdServiceResolver
from marie.serve.runtimes.gateway.marie import MarieServerGateway
from marie.state.state_store import DesiredStore, StatusStore


async def test_gateway_preserves_worker_status_on_watch_updates(monkeypatch) -> None:
    port = os.getenv('MARIE_SUSPENSION_HA_ETCD_PORT')
    if not port:
        pytest.skip('requires disposable etcd')
    etcd = EtcdClient('127.0.0.1', int(port), namespace='watch' + uuid4().hex)
    gateway = object.__new__(MarieServerGateway)
    gateway._loop = asyncio.get_running_loop()
    gateway.logger = Mock()
    gateway.etcd_client = etcd
    gateway.resolver = EtcdServiceResolver(etcd_client=etcd, start_listener=False)
    gateway.desired_store = DesiredStore(etcd)
    gateway.status_store = StatusStore(etcd)
    gateway.desired_map = {}
    gateway.status_map = {}
    gateway.state_events_queue = asyncio.Queue()
    gateway._service_readiness = {}
    gateway.deployment_nodes = {}
    monkeypatch.setattr('marie.serve.runtimes.servers.marie_gateway.ClusterState', Mock())
    node = ('127.0.0.1:5000', 'worker')
    owner = 'worker/rep-0@127.0.0.1:5000'
    processor = asyncio.create_task(gateway.process_state_events())
    try:
        seed = gateway.desired_store.schedule_new_epoch(*node)
        await gateway._start_state_watch()
        await asyncio.wait_for(gateway.state_events_queue.join(), 3)
        assert gateway.desired_map[node] == seed

        desired = gateway.desired_store.schedule_new_epoch(*node, {'job_id': 'job'})
        assert gateway.status_store.claim(*node, owner, desired.epoch)
        assert gateway.status_store.set_serving(*node, owner, epoch=desired.epoch)
        serving = gateway.status_store.read(*node)
        async with asyncio.timeout(3):
            while gateway.status_map.get(node) != serving:
                await asyncio.sleep(0.01)
        assert gateway.desired_map[node] == desired
        assert gateway.status_store.set_not_serving(*node, owner, epoch=desired.epoch)
        idle = gateway.status_store.read(*node)
        async with asyncio.timeout(3):
            while gateway.status_map.get(node) != idle:
                await asyncio.sleep(0.01)
    finally:
        processor.cancel()
        await asyncio.gather(processor, return_exceptions=True)
        gateway.resolver.stop()
        etcd.close()
