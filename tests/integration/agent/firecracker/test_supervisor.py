from __future__ import annotations

from pathlib import Path
from threading import Event, Thread

import pytest


@pytest.mark.parametrize(
    'capability,expected',
    [
        (None, None),
        ('text', None),
        ('invoice', None),
        ('unsafe', None),
        ('sandbox', 'sandbox'),
    ],
)
def test_signed_profile_controls_input_capability(tmp_path, capability, expected):
    import base64
    import hashlib
    import json

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from deploy.firecracker.profile import load_profile

    key = Ed25519PrivateKey.generate()
    profile = {
        'profile': 'fixture',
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
        'capability': 'sandbox',
        'profile': 'test',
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
