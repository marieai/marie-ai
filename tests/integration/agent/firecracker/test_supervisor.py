from __future__ import annotations

import os
import socket
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread

import pytest


@pytest.mark.parametrize(
    'capability,expected', [(None, 'text'), ('invoice', 'invoice'), ('unsafe', None)]
)
def test_signed_profile_controls_input_capability(tmp_path, capability, expected):
    import base64
    import hashlib
    import json

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from deploy.firecracker.profile import load_profile

    key = Ed25519PrivateKey.generate()
    profile = {
        'model': 'fixture',
        'model_url': 'https://model.example/chat/completions',
        'sdk_version': '1.69.0',
        **{
            name + '_sha256': 'a' * 64
            for name in ('kernel', 'rootfs', 'jailer', 'firecracker')
        },
    }
    if capability is not None:
        profile['capability'] = capability
    raw = json.dumps(profile).encode()
    (tmp_path / 'profile.json').write_bytes(raw)
    (tmp_path / 'profile.sig').write_bytes(base64.b64encode(key.sign(raw)))
    arguments = (
        tmp_path,
        hashlib.sha256(raw).hexdigest(),
        base64.b64encode(key.public_key().public_bytes_raw()).decode(),
    )
    if expected is None:
        with pytest.raises(ValueError, match='capability'):
            load_profile(*arguments, verify_assets=False)
    else:
        assert load_profile(*arguments, verify_assets=False)['capability'] == expected


def test_control_passes_only_connected_fd_and_acknowledges_reaping(
    tmp_path: Path,
) -> None:
    from deploy.firecracker.supervisor import (
        Supervisor,
        SupervisorClient,
        SupervisorError,
    )

    reaped = Event()
    work = tmp_path / 'control'
    payload = tmp_path / 'invoice'
    payload.write_bytes(b'synthetic invoice')
    profile = 'a' * 64

    @contextmanager
    def launch(attempt: str, slot: int, timeout: float, fd: int | None):
        assert os.pread(fd, 256, 0) == b'synthetic invoice'
        left, right = socket.socketpair()
        with left, right:
            right.sendall(b'vm')
            yield left
        reaped.set()

    service = Supervisor(
        os.getuid(),
        profile,
        1,
        lambda job, attempt: job == 'owned',
        launch,
        capability='invoice',
    )
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(str(work))
        listener.listen()

        def accept_one() -> None:
            conn, _ = listener.accept()
            with conn:
                service.handle(conn)

        worker = Thread(target=accept_one)
        worker.start()
        client = SupervisorClient(work, 'owned', 'a', profile, os.getuid())
        with client.open(10, input_image=payload) as channel:
            assert channel.recv(2) == b'vm'
            assert not reaped.is_set()
        assert reaped.is_set()
        worker.join(3)

        worker = Thread(target=accept_one)
        worker.start()
        with pytest.raises(SupervisorError):
            with SupervisorClient(work, 'other', 'b', profile, os.getuid()).open(5):
                pytest.fail('unowned attempt received a VM')
        worker.join(3)


@pytest.mark.parametrize(
    'capability,attach,allowed',
    [
        ('invoice', True, True),
        ('invoice', False, True),
        ('text', True, False),
    ],
)
def test_scheduled_input_drive_requires_signed_invoice_capability(
    tmp_path, capability, attach, allowed
):
    from deploy.firecracker.supervisor import (
        Supervisor,
        SupervisorClient,
        SupervisorError,
    )

    payload = tmp_path / 'input'
    payload.write_bytes(b'invoice')
    launched, claimed = [], []

    @contextmanager
    def launch(key, slot, seconds, fd):
        launched.append(fd is not None)
        if fd is not None:
            assert os.pread(fd, 7, 0) == b'invoice'
        left, right = socket.socketpair()
        with left, right:
            yield left

    def claim(*identity):
        claimed.append(identity)
        return identity == ('job', 'attempt', 'owner', 'b' * 64)

    service = Supervisor(
        os.getuid(), 'a' * 64, 1, claim, launch, claim=claim, capability=capability
    )
    path = tmp_path / 'control'
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(str(path))
        listener.listen()

        def accept():
            conn, _ = listener.accept()
            with conn:
                service.handle(conn)

        handler = Thread(target=accept)
        handler.start()
        client = SupervisorClient(
            path, 'job', 'attempt', 'a' * 64, os.getuid(), 'owner', 'b' * 64
        )
        if allowed:
            with client.open(5, input_image=payload if attach else None):
                pass
        else:
            with pytest.raises(SupervisorError):
                with client.open(5, input_image=payload):
                    pytest.fail('text profile acquired input drive')
        handler.join(3)
        assert not handler.is_alive()
    assert launched == ([attach] if allowed else [])
    assert bool(claimed) == allowed
    assert service.slots == {0}


def test_spent_attempt_survives_supervisor_restart(tmp_path: Path) -> None:
    from deploy.firecracker.jailer import JailedRunner
    from deploy.firecracker.supervisor import SupervisorError

    # Asset staging fails before exec. Reconnecting cannot start this attempt again.
    state = tmp_path / 'state'
    state.mkdir()
    runner = JailedRunner(tmp_path / 'missing', state, 'marie-test', 30000, 30000)
    key = 'f' * 64
    with pytest.raises(FileNotFoundError):
        with runner.open(key, 0, 10, None):
            pytest.fail('missing profile launched')
    restarted = JailedRunner(tmp_path / 'missing', state, 'marie-test', 30000, 30000)
    restarted.reconcile()
    with pytest.raises(SupervisorError, match='already acquired'):
        with restarted.open(key, 0, 10, None):
            pytest.fail('retransmission launched')


def test_released_receipt_is_bound_to_job_and_attempt(tmp_path: Path) -> None:
    import hashlib

    from deploy.firecracker.supervisor import Supervisor, SupervisorClient

    path = tmp_path / 'supervisor'
    profile = 'a' * 64
    key = hashlib.sha256(b'job/reaped').hexdigest()
    service = Supervisor(
        os.getuid(),
        profile,
        1,
        lambda *_: False,
        None,
        cleaned=lambda candidate: candidate == key,
    )
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(str(path))
        listener.listen()
        for attempt, expected in [('reaped', True), ('another', False)]:

            def query() -> None:
                conn, _ = listener.accept()
                with conn:
                    service.handle(conn)

            worker = Thread(target=query)
            worker.start()
            client = SupervisorClient(path, 'job', attempt, profile, os.getuid())
            assert client.cleaned() is expected
            worker.join(3)


def test_revoked_claim_reaps_before_context_exit_and_still_acknowledges(
    tmp_path: Path,
) -> None:
    from deploy.firecracker.supervisor import Supervisor, SupervisorClient

    revoked, reaped = Event(), Event()

    @contextmanager
    def launch(*args):
        left, right = socket.socketpair()
        with left, right:
            yield left
        reaped.set()

    profile = 'f' * 64
    service = Supervisor(
        os.getuid(), profile, 1, lambda *_: not revoked.is_set(), launch
    )
    endpoint = tmp_path / 'control'
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(str(endpoint))
        listener.listen()

        def worker() -> None:
            connection, _ = listener.accept()
            with connection:
                service.handle(connection)

        handler = Thread(target=worker)
        handler.start()
        with SupervisorClient(endpoint, 'job', 'attempt', profile, os.getuid()).open(
            10
        ):
            revoked.set()
            assert reaped.wait(5)
            handler.join(5)


def test_supervisor_sigkill_triggers_independent_vmm_reaper(tmp_path: Path) -> None:
    import subprocess
    import sys
    import time

    pidfile = tmp_path / 'child'
    launcher = """
import sys, time
from pathlib import Path
from deploy.firecracker.runner import watched_process
child = ['python3', '-c', 'import os,sys,time;open(sys.argv[1],"w").write(str(os.getpid()));time.sleep(60)', sys.argv[1]]
with watched_process(child, Path(sys.argv[1]).parent, time.monotonic()+15):
    time.sleep(30)
"""
    with subprocess.Popen([sys.executable, '-c', launcher, str(pidfile)]) as parent:
        try:
            until = time.monotonic() + 5
            while (
                not pidfile.exists()
                and parent.poll() is None
                and time.monotonic() < until
            ):
                time.sleep(0.03)
            assert pidfile.exists()
            child = Path('/proc') / pidfile.read_text()
            parent.kill()
            parent.wait(timeout=3)
            until = time.monotonic() + 4
            while child.exists() and time.monotonic() < until:
                time.sleep(0.03)
            assert not child.exists()
        finally:
            parent.kill()


def test_outbox_seal_prevents_later_launch_but_cannot_mark_live_allocation_reaped(
    tmp_path: Path,
) -> None:
    from deploy.firecracker.jailer import JailedRunner
    from deploy.firecracker.supervisor import SupervisorError

    runner = JailedRunner(tmp_path, tmp_path, 'marie-tests', 1000, 2000)
    key = 'a' * 64
    assert runner.seal_unlaunched(key)
    with pytest.raises(SupervisorError, match='already acquired'):
        with runner.open(key, 0, 3, None):
            pytest.fail('acquired after sealing cleanup')
    live = 'b' * 64
    (tmp_path / 'inventory' / live).mkdir()
    assert not runner.seal_unlaunched(live)
    assert not runner.cleaned(live)


def test_cleanup_cannot_seal_while_launch_is_staging_assets(
    tmp_path: Path, monkeypatch
) -> None:
    from deploy.firecracker.jailer import JailedRunner

    runner = JailedRunner(tmp_path, tmp_path, 'marie-tests', 1000, 2000)
    staging, finish = Event(), Event()
    key = 'c' * 64

    def copy(*args) -> None:
        staging.set()
        assert finish.wait(3)
        raise FileNotFoundError('deployment fixture missing')

    monkeypatch.setattr('deploy.firecracker.jailer.shutil.copyfile', copy)

    def attempt() -> None:
        with pytest.raises(FileNotFoundError):
            with runner.open(key, 0, 10, None):
                pytest.fail('missing assets booted')

    worker = Thread(target=attempt)
    worker.start()
    try:
        assert staging.wait(3)
        assert not runner.seal_unlaunched(key)
    finally:
        finish.set()
        worker.join(3)
    assert runner.cleaned(key)


def test_pinned_profile_survives_source_directory_upgrade(tmp_path: Path) -> None:
    import base64
    import hashlib
    import json

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from deploy.firecracker.service import pin_profile

    source, state = tmp_path / 'deploy', tmp_path / 'state'
    source.mkdir()
    state.mkdir()
    profile = {
        'sdk_version': '1.69.0',
        'model': 'aimock',
        'model_url': 'http://localhost/v1/chat/completions',
    }
    for name in ('firecracker', 'jailer', 'kernel', 'rootfs'):
        data = (name + ' A').encode()
        (source / name).write_bytes(data)
        profile[name + '_sha256'] = hashlib.sha256(data).hexdigest()
    key = Ed25519PrivateKey.generate()
    manifest = json.dumps(profile).encode()
    (source / 'profile.json').write_bytes(manifest)
    (source / 'profile.sig').write_bytes(base64.b64encode(key.sign(manifest)))
    digest = hashlib.sha256(manifest).hexdigest()
    anchor = base64.b64encode(key.public_key().public_bytes_raw()).decode()
    pinned = pin_profile(source, state, digest, anchor)
    (source / 'rootfs').write_bytes(b'B')
    assert (pinned / 'rootfs').read_bytes() == b'rootfs A'
    assert pin_profile(source, state, digest, anchor) == pinned


def test_unreadable_reaper_lock_fails_closed_for_capacity(tmp_path: Path) -> None:
    from deploy.firecracker.jailer import JailedRunner
    from deploy.firecracker.supervisor import CleanupUnconfirmed

    runner = JailedRunner(tmp_path, tmp_path, 'marie-test', 30000, 30000)
    key = 'd' * 64
    record = tmp_path / 'inventory' / key
    (record / 'owner.lock').mkdir(parents=True)
    with pytest.raises(CleanupUnconfirmed):
        runner.reconcile()
    assert not runner.cleaned(key)
