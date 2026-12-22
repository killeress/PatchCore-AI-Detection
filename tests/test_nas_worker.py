from contextlib import contextmanager
from datetime import datetime, timedelta
import io
import sqlite3
from types import SimpleNamespace

import pytest

import capi_nas_worker as worker
from capi_nas_worker import enqueue_due, init_queue, read_status, run_one_batch, quiesce


def test_overdue_ticks_queue_every_trigger_in_order():
    db = sqlite3.connect(':memory:')
    start = datetime(2026, 12, 21)
    init_queue(db, start)
    assert enqueue_due(db, start + timedelta(minutes=90), 30) == 3
    rows = db.execute('SELECT scheduled_at FROM nas_batches ORDER BY id').fetchall()
    assert [row[0] for row in rows] == [
        '2026-12-21T00:30:00', '2026-12-21T01:00:00', '2026-12-21T01:30:00']
    assert enqueue_due(db, start + timedelta(minutes=90), 30) == 0


def test_interval_change_preserves_old_due_triggers_then_uses_change_boundary():
    db = sqlite3.connect(':memory:')
    start = datetime(2026, 12, 21)
    init_queue(db, start)
    assert enqueue_due(db, start + timedelta(minutes=10), 30) == 0
    assert enqueue_due(db, start + timedelta(minutes=75), 20) == 2
    assert enqueue_due(db, start + timedelta(minutes=115), 20) == 2
    rows = db.execute('SELECT scheduled_at FROM nas_batches ORDER BY id').fetchall()
    assert [row[0] for row in rows] == ['2026-12-21T00:30:00', '2026-12-21T01:00:00',
                                        '2026-12-21T01:35:00', '2026-12-21T01:55:00']


def test_invalid_interval_does_not_change_queue():
    db = sqlite3.connect(':memory:')
    init_queue(db, datetime(2026, 12, 21))
    with pytest.raises(ValueError):
        enqueue_due(db, datetime(2026, 12, 21, 1), 0)
    assert db.execute('SELECT count(*) FROM nas_batches').fetchone()[0] == 0


def test_restart_returns_interrupted_batch_to_pending_without_reordering():
    db = sqlite3.connect(':memory:')
    start = datetime(2026, 12, 21)
    init_queue(db, start)
    enqueue_due(db, start + timedelta(minutes=60), 30)
    db.execute("UPDATE nas_batches SET status='running' WHERE id=1")
    db.commit()
    init_queue(db, start + timedelta(days=1))
    assert db.execute('SELECT scheduled_at, status FROM nas_batches ORDER BY id').fetchall() == [
        ('2026-12-21T00:30:00', 'pending'), ('2026-12-21T01:00:00', 'pending')]


@pytest.mark.parametrize('metadata', [None, 1])
def test_tracking_unavailable_never_calls_smb(metadata):
    db = sqlite3.connect(':memory:')
    if metadata is not None:
        db.execute('CREATE TABLE nas_metadata(singleton INTEGER, tracking_failed INTEGER)')
        db.execute('INSERT INTO nas_metadata VALUES(1, ?)', (metadata,))
    class ForbiddenSMB:
        def __getattr__(self, name):
            raise AssertionError('SMB must not be accessed')
    result = run_one_batch(db, {'password': 'fixture'}, ForbiddenSMB(), datetime(2026, 12, 21))
    assert not result['ready']
    assert result['errors'] == ['TRACKING_FAILED']


def test_batch_reports_unowned_scope_and_still_uploads_unaffected_picture():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER, tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.commit()
    candidate = SimpleNamespace(event_id=1, record_id=1, source_id=1, kind='overview', source_path='image.jpg')

    class Found(list):
        invalid_references = 0
        tracking_anomalies = 1

    @contextmanager
    def reader():
        yield db

    @contextmanager
    def snapshot(item):
        yield 'snapshot.jpg', 6

    class SMB:
        def upload(self, path, directory, name, attempt):
            return SimpleNamespace(remote_name=name, bytes_uploaded=6)

    config = {'password': 'fixture', 'enabled_types': {'overview': True}, '_worker': {
        'reader': reader, 'discover': lambda conn, settings: Found([candidate]),
        'allocate_target': lambda conn, item: 'day/machine/pid/image.jpg',
        'permit': lambda conn, item: 'permit', 'revalidate': lambda conn, permit: True,
        'snapshot': snapshot}}
    result = run_one_batch(db, config, SMB(), datetime(2026, 12, 21))
    assert result['success'] == 1
    assert 'TRACKING_FAILED' in result['errors']


def test_batch_enabled_defaults_to_true_for_legacy_config():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER, tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.commit()
    item = SimpleNamespace(event_id=1, record_id=1, source_id=1, kind='overview',
                           source_path='legacy.jpg')

    @contextmanager
    def reader():
        yield db

    @contextmanager
    def snapshot(candidate):
        yield 'snapshot.jpg', 6

    class SMB:
        def upload(self, path, directory, name, attempt):
            return SimpleNamespace(remote_name=name, bytes_uploaded=6)

    config = {'password': 'fixture', 'enabled_types': {'overview': True}, '_worker': {
        'reader': reader, 'discover': lambda conn, settings: [item],
        'allocate_target': lambda conn, candidate: 'p/legacy.jpg',
        'permit': lambda conn, candidate: 'permit', 'revalidate': lambda conn, permit: True,
        'snapshot': snapshot}}
    assert run_one_batch(db, config, SMB(), datetime(2026, 12, 21))['success'] == 1


def test_disabled_batch_discovers_and_records_queue_without_upload_or_smb_factory():
    main = sqlite3.connect(':memory:')
    main.execute('CREATE TABLE nas_metadata(singleton INTEGER, tracking_failed INTEGER)')
    main.execute('INSERT INTO nas_metadata VALUES(1,0)')
    main.commit()
    ledger = sqlite3.connect(':memory:')
    item = SimpleNamespace(event_id=1, record_id=1, source_id=1, kind='overview',
                           source_path='paused.jpg')

    @contextmanager
    def reader():
        yield main

    settings = {'enabled': False, 'password': 'fixture', 'interval_minutes': 30,
                'enabled_types': {'overview': True}}
    deps = {'reader': reader, 'discover': lambda conn, config: [item],
            'allocate_target': lambda conn, candidate: 'p/paused.jpg',
            'permit': lambda conn, candidate: pytest.fail('disabled worker must not permit uploads'),
            'revalidate': lambda conn, permit: pytest.fail('disabled worker must not revalidate'),
            'snapshot': lambda candidate: pytest.fail('disabled worker must not snapshot')}
    now = datetime(2026, 12, 21, 1)
    init_queue(ledger, now - timedelta(minutes=30))

    result = worker._process_tick(main, ledger, lambda: settings,
                                  lambda config: pytest.fail('disabled worker must not create SMB'),
                                  deps, now, lambda: False)

    assert result == 0
    assert ledger.execute('SELECT status FROM nas_batches').fetchone() == ('done',)
    assert ledger.execute('SELECT state FROM nas_uploads').fetchone() == ('pending',)
    assert ledger.execute('SELECT last_run,last_success,last_errors FROM nas_worker_runs').fetchone() == (
        now.isoformat(), 0, '["WAITING_CONFIG"]')


def test_reenabled_batch_resumes_preserved_retry_without_resending_success():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER, tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.commit()
    ledger = sqlite3.connect(':memory:')
    items = [SimpleNamespace(event_id=n, record_id=n, source_id=n, kind='overview',
                             source_path=f'{n}.jpg') for n in (1, 2)]

    @contextmanager
    def reader():
        yield db

    @contextmanager
    def snapshot(item):
        yield str(item.source_path), 6

    calls = []
    class SMB:
        def upload(self, path, directory, name, attempt):
            calls.append(name)
            return SimpleNamespace(remote_name=name, bytes_uploaded=6)

    disabled = {'enabled': False, 'password': 'fixture', 'enabled_types': {'overview': True}, '_worker': {
        'ledger': ledger, 'reader': reader, 'discover': lambda conn, config: items[:1],
        'allocate_target': lambda conn, item: 'p/' + str(item.source_path),
        'permit': lambda conn, item: 'permit', 'revalidate': lambda conn, permit: True,
        'snapshot': snapshot}}
    first = run_one_batch(db, disabled, SMB(), datetime(2026, 12, 21))
    assert first['ready'] is True and first['errors'] == ['WAITING_CONFIG']
    assert calls == []

    enabled = dict(disabled, enabled=True,
                   _worker=dict(disabled['_worker'], discover=lambda conn, config: items))
    resumed = run_one_batch(db, enabled, SMB(), datetime(2026, 12, 21, 0, 1))
    assert resumed['success'] == 2 and resumed['errors'] == []
    run_one_batch(db, enabled, SMB(), datetime(2026, 12, 21, 0, 2))
    assert calls == ['1.jpg', '2.jpg']
    assert ledger.execute('SELECT state FROM nas_uploads ORDER BY record_id').fetchall() == [
        ('success',), ('success',)]


def test_pause_preserves_existing_retry_and_missing_until_reenabled():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER, tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.commit()
    items = [SimpleNamespace(event_id=n, record_id=n, source_id=n, kind='overview',
                             source_path=f'{n}.jpg') for n in (1, 2)]

    @contextmanager
    def reader():
        yield db

    @contextmanager
    def snapshot(item):
        if item.record_id == 2:
            raise FileNotFoundError()
        yield str(item.source_path), 6

    worker_deps = {
        'reader': reader, 'discover': lambda conn, config: items,
        'allocate_target': lambda conn, item: 'p/' + str(item.source_path),
        'permit': lambda conn, item: 'permit', 'revalidate': lambda conn, permit: True,
        'snapshot': snapshot}
    class RetryingSMB:
        def upload(self, path, directory, name, attempt):
            raise type('NetworkFailure', (RuntimeError,), {'category': 'network timeout'})()

    enabled = {'password': 'fixture', 'enabled_types': {'overview': True}, '_worker': worker_deps}
    assert run_one_batch(db, enabled, RetryingSMB(), datetime(2026, 12, 21))['retry'] == 1
    assert db.execute('SELECT state,attempt FROM nas_uploads ORDER BY record_id').fetchall() == [
        ('retry', 1), ('missing', 0)]

    paused = dict(enabled, enabled=False,
                  _worker=dict(worker_deps, permit=lambda *args: pytest.fail('must not permit while paused'),
                               revalidate=lambda *args: pytest.fail('must not revalidate while paused'),
                               snapshot=lambda *args: pytest.fail('must not snapshot while paused')))
    paused_result = run_one_batch(db, paused, None, datetime(2026, 12, 21, 0, 1))
    assert (paused_result['retry'], paused_result['missing']) == (1, 1)
    assert db.execute('SELECT state,attempt FROM nas_uploads ORDER BY record_id').fetchall() == [
        ('retry', 1), ('missing', 0)]


def test_status_missing_db_is_not_ready_and_does_not_create_it():
    result = read_status('not-a-real-nas-status.sqlite', 'not-a-real-private-directory')
    assert result['ready'] is False
    assert [result[k] for k in ('success', 'pending', 'retry', 'missing')] == [0, 0, 0, 0]
    assert result['errors'] == ['DB_UNAVAILABLE']


def test_quiesce_requests_stop_and_returns_zero_only_after_lock_acquired():
    calls = []
    class Lock:
        def acquire(self):
            calls.append('lock')
            return True
        def release(self):
            calls.append('release')
    assert quiesce(lambda: calls.append('stop'), Lock(), 30, lambda: 0, lambda _: None) == 0
    assert calls == ['stop', 'lock', 'release']


def test_quiesce_timeout_keeps_request_and_returns_failure():
    calls = []
    class Lock:
        def acquire(self):
            calls.append('lock')
            return False
        def release(self):
            raise AssertionError('not acquired')
    assert quiesce(lambda: calls.append('stop'), Lock(), 0, lambda: 0, lambda _: None) != 0
    assert calls == ['stop', 'lock']


@pytest.mark.parametrize('timeout', [float('nan'), float('inf'), -1])
def test_quiesce_rejects_nonfinite_or_negative_timeout(timeout):
    with pytest.raises(ValueError):
        quiesce(lambda: None, object(), timeout)


def test_resume_clears_stop_without_touching_database_or_starting_worker(monkeypatch):
    import capi_nas_config
    calls = []
    class PrivatePath:
        def lstat(self):
            return object()
    @contextmanager
    def private_directory(path):
        yield 'private'
    monkeypatch.setattr(worker, '_paths', lambda path: ('unused-db', PrivatePath()))
    monkeypatch.setattr(capi_nas_config, '_private_directory', private_directory)
    monkeypatch.setattr(worker, '_marker', lambda directory, create: calls.append((directory, create)))
    assert worker.main(['resume', '--config', 'unused']) == 0
    assert calls == [('private', False)]


def test_resume_does_not_treat_broken_private_directory_link_as_absent(monkeypatch):
    import capi_nas_config
    class PrivatePath:
        def exists(self):
            return False
        def lstat(self):
            return object()
    monkeypatch.setattr(worker, '_paths', lambda path: ('unused-db', PrivatePath()))
    def reject_link(path):
        raise ValueError('insecure')
    monkeypatch.setattr(capi_nas_config, '_private_directory', reject_link)
    assert worker.main(['resume', '--config', 'unused']) != 0


def test_tick_missing_marker_does_not_initialize_queue(monkeypatch, capsys):
    monkeypatch.setattr(worker, '_paths', lambda path: ('unused-db', 'unused-dir'))
    monkeypatch.setattr(worker, '_tick', lambda *args: 1)
    monkeypatch.setattr(worker, 'init_queue', lambda *args: pytest.fail('must not initialize baseline or queue'))
    assert worker.main(['tick', '--config', 'unused']) != 0


@pytest.mark.parametrize('cleanup_error', [False, True])
@pytest.mark.parametrize('separate_ledger', [False, True])
def test_batch_commits_attempt_before_upload_and_never_resends_success(cleanup_error, separate_ledger):
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER, tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.commit()
    ledger = sqlite3.connect(':memory:') if separate_ledger else db
    candidate = SimpleNamespace(event_id=7, record_id=2, source_id=4, kind='overview', source_path='image.jpg')
    reads = []
    @contextmanager
    def reader():
        connection = sqlite3.connect(':memory:')
        connection.execute('CREATE TABLE nas_metadata(singleton INTEGER, tracking_failed INTEGER)')
        connection.execute('INSERT INTO nas_metadata VALUES(1,0)')
        connection.commit()
        reads.append(connection)
        try:
            yield connection
        finally:
            connection.close()
    @contextmanager
    def snapshot(candidate):
        yield ('snapshot.jpg', 6)
        if cleanup_error:
            raise FileNotFoundError('fixture-secret')
    class SMB:
        calls = []
        def upload(self, local, directory, name, attempt):
            assert not ledger.in_transaction
            assert ledger.execute('SELECT state, attempt FROM nas_uploads').fetchone() == ('in_flight', 0)
            self.calls.append((local, directory, name, attempt))
            return SimpleNamespace(remote_name=name, bytes_uploaded=6)
    smb = SMB()
    config = {'password': 'fixture', 'enabled_types': {'overview': True}, '_worker': {
        'discover': lambda connection, config: [candidate],
        'allocate_target': lambda connection, candidate: 'day/machine/pid/image.jpg',
        'ledger': ledger,
        'reader': reader, 'permit': lambda connection, item: 'permit',
        'revalidate': lambda connection, permit: True, 'snapshot': snapshot}}
    assert run_one_batch(db, config, smb, datetime(2026, 12, 21))['success'] == 1
    assert len(reads) >= 4 and len(set(map(id, reads))) == len(reads)
    assert run_one_batch(db, config, smb, datetime(2026, 12, 21))['success'] == 0
    assert smb.calls == [('snapshot.jpg', 'day/machine/pid', 'image.jpg', 0)]


@pytest.mark.parametrize('conflict', [False, True])
def test_batch_retries_failed_attempt_with_different_suffix_and_keeps_secret_out(conflict):
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER, tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.commit()
    item = SimpleNamespace(event_id=8, record_id=2, source_id=5, kind='overview', source_path='image.jpg')
    @contextmanager
    def reader():
        connection = sqlite3.connect(':memory:')
        connection.execute('CREATE TABLE nas_metadata(singleton INTEGER, tracking_failed INTEGER)')
        connection.execute('INSERT INTO nas_metadata VALUES(1,0)')
        connection.commit()
        try:
            yield connection
        finally:
            connection.close()
    @contextmanager
    def snapshot(candidate):
        yield ('snapshot.jpg', 6)
    class NetworkError(RuntimeError):
        category = 'conflict' if conflict else 'network timeout'
    class SMB:
        calls = []
        def upload(self, local, directory, name, attempt):
            self.calls.append(attempt)
            if attempt == 0:
                raise NetworkError('fixture-secret')
            return SimpleNamespace(remote_name='image_retry1.jpg', bytes_uploaded=6)
    config = {'password': 'fixture-secret', 'enabled_types': {'overview': True}, '_worker': {
        'discover': lambda connection, config: [item], 'allocate_target': lambda c, i: 'p/image.jpg',
        'reader': reader, 'permit': lambda c, i: 'permit', 'revalidate': lambda c, p: True,
        'snapshot': snapshot}}
    smb = SMB()
    first = run_one_batch(db, config, smb, datetime(2026, 12, 21))
    if conflict:
        assert first['errors'] == ['UPLOAD_FAILED']
        assert db.execute('SELECT state,attempt FROM nas_uploads').fetchone() == ('blocked', 0)
        assert run_one_batch(db, config, smb, datetime(2026, 12, 21))['success'] == 0
        assert smb.calls == [0]
        return
    assert first['retry'] == 1 and first['errors'] == ['NETWORK_ERROR']
    assert 'fixture-secret' not in repr(first)
    second = run_one_batch(db, config, smb, datetime(2026, 12, 21))
    assert second['success'] == 1 and smb.calls == [0, 1]


def test_snapshot_copy_streams_all_bytes():
    source, destination = io.BytesIO(b'first\x00last'), io.BytesIO()
    assert worker._copy_snapshot(source, destination) == 10
    assert destination.getvalue() == b'first\x00last'


def _mock_snapshot_root(monkeypatch, root, alias=None):
    from pathlib import Path
    configured = alias if alias is not None else root
    monkeypatch.setattr(worker, 'Path', lambda value: SimpleNamespace(resolve=lambda: root)
                        if value == configured else Path(value))


@pytest.mark.parametrize('link', ['fixture-root', 'swapped', 'image.jpg'])
def test_snapshot_rejects_directory_replaced_by_symlink(monkeypatch, link):
    from pathlib import Path

    root = Path.cwd() / 'fixture-root'
    item = SimpleNamespace(source_path=root / 'swapped' / 'image.jpg')
    opened = []
    closed = []
    _mock_snapshot_root(monkeypatch, root)
    monkeypatch.setattr(worker, '_secure_open_supported', lambda: True, raising=False)
    monkeypatch.setattr(worker.os, 'O_NOFOLLOW', 0x100000, raising=False)
    monkeypatch.setattr(worker.os, 'O_DIRECTORY', 0x200000, raising=False)

    def fake_open(path, flags, *args, **kwargs):
        opened.append(str(path))
        # A full-path open follows the replaced intermediate directory.
        assert str(path) != str(item.source_path), 'opened through swapped directory'
        assert flags & worker.os.O_NOFOLLOW
        if len(opened) > 1:
            assert 'dir_fd' in kwargs
        if str(path) != 'image.jpg':
            assert flags & worker.os.O_DIRECTORY
        if str(path) == link:
            raise PermissionError('symlink rejected')
        return len(opened) + 10

    monkeypatch.setattr(worker.os, 'open', fake_open)
    monkeypatch.setattr(worker.os, 'close', closed.append)
    monkeypatch.setattr(worker.tempfile, 'mkstemp', lambda **kwargs: pytest.fail('must not create snapshot'))
    with pytest.raises(PermissionError):
        with worker.snapshot_file('private', item, heatmap_root=root):
            pytest.fail('must not expose snapshot')
    assert link in opened
    assert sorted(closed) == list(range(11, 10 + len(opened)))


@pytest.mark.parametrize('source', ['outside/image.jpg', 'fixture-root/../outside/image.jpg'])
def test_snapshot_rejects_outside_path_before_open(monkeypatch, source):
    from pathlib import Path
    root = Path.cwd() / 'fixture-root'
    item = SimpleNamespace(source_path=Path.cwd() / source)
    _mock_snapshot_root(monkeypatch, root)
    monkeypatch.setattr(worker, '_secure_open_supported', lambda: True, raising=False)
    monkeypatch.setattr(worker.os, 'open', lambda *args, **kwargs: pytest.fail('must not open outside path'))
    with pytest.raises(ValueError):
        with worker.snapshot_file('private', item, heatmap_root=root):
            pytest.fail('must not expose snapshot')


def test_snapshot_fails_closed_when_secure_open_unavailable(monkeypatch):
    from pathlib import Path
    root = Path.cwd() / 'fixture-root'
    item = SimpleNamespace(source_path=root / 'image.jpg')
    monkeypatch.setattr(worker, '_secure_open_supported', lambda: False, raising=False)
    monkeypatch.setattr(worker.os, 'open', lambda *args, **kwargs: pytest.fail('must not open'))
    with pytest.raises(NotImplementedError):
        with worker.snapshot_file('private', item, heatmap_root=root):
            pytest.fail('must not expose snapshot')


def test_snapshot_accepts_configured_root_alias_after_normalization(monkeypatch):
    import stat
    from pathlib import Path
    alias = Path.cwd() / 'fixture-alias'
    root = Path.cwd() / 'fixture-physical-root'
    item = SimpleNamespace(source_path=root / 'image.jpg')
    opened = []
    _mock_snapshot_root(monkeypatch, root, alias)
    monkeypatch.setattr(worker, '_secure_open_supported', lambda: True)
    monkeypatch.setattr(worker.os, 'O_NOFOLLOW', 0x100000, raising=False)
    monkeypatch.setattr(worker.os, 'O_DIRECTORY', 0x200000, raising=False)
    def fake_open(path, flags, *args, **kwargs):
        assert flags & worker.os.O_NOFOLLOW
        if opened:
            assert kwargs['dir_fd'] == len(opened) + 10
        opened.append(str(path))
        return len(opened) + 10
    class ReachedCopy(Exception):
        pass
    def stop_before_copy(**kwargs):
        raise ReachedCopy()
    monkeypatch.setattr(worker.os, 'open', fake_open)
    monkeypatch.setattr(worker.os, 'close', lambda fd: None)
    monkeypatch.setattr(worker.os, 'fstat', lambda fd: SimpleNamespace(st_mode=stat.S_IFREG))
    monkeypatch.setattr(worker.tempfile, 'mkstemp', stop_before_copy)
    with pytest.raises(ReachedCopy):
        with worker.snapshot_file('private', item, heatmap_root=alias):
            pytest.fail('must not expose snapshot')
    assert 'fixture-physical-root' in opened and 'fixture-alias' not in opened


def test_batch_never_uploads_when_secure_snapshot_is_unavailable(monkeypatch):
    from pathlib import Path
    root = Path.cwd() / 'fixture-root'
    item = SimpleNamespace(event_id=1, record_id=1, source_id=1, kind='overview',
                           source_path=root / 'image.jpg')
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.commit()
    @contextmanager
    def reader():
        yield db
    monkeypatch.setattr(worker, '_secure_open_supported', lambda: False)
    class NoUpload:
        def upload(self, *args):
            pytest.fail('must not upload when secure opening is unavailable')
    settings = {'password': 'fixture', 'enabled_types': {'overview': True}, '_worker': {
        'reader': reader, 'discover': lambda c, cfg: [item], 'allocate_target': lambda c, i: 'p/image.jpg',
        'permit': lambda c, i: 'permit', 'revalidate': lambda c, p: True,
        'snapshot': lambda i: worker.snapshot_file('private', i, heatmap_root=root)}}
    result = run_one_batch(db, settings, NoUpload(), datetime(2026, 12, 21))
    assert result == {'ready': False, 'errors': ['UPLOAD_FAILED']}
    assert db.execute('SELECT state FROM nas_uploads').fetchone() == ('pending',)


@pytest.mark.parametrize('change', [None, 'mtime', 'size', 'copied_size'])
def test_snapshot_copies_opened_file_and_cleans_up(monkeypatch, change):
    import stat
    from pathlib import Path
    root = Path.cwd() / 'fixture-root'
    item = SimpleNamespace(source_path=root / 'image.jpg')
    descriptors = []
    closed = []
    removed = []
    contents = []
    _mock_snapshot_root(monkeypatch, root)
    monkeypatch.setattr(worker, '_secure_open_supported', lambda: True, raising=False)
    monkeypatch.setattr(worker.os, 'O_NOFOLLOW', 0x100000, raising=False)
    monkeypatch.setattr(worker.os, 'O_DIRECTORY', 0x200000, raising=False)

    def fake_open(path, flags, *args, **kwargs):
        assert flags & worker.os.O_NOFOLLOW
        if descriptors:
            assert kwargs['dir_fd'] == descriptors[-1]
        if str(path) != 'image.jpg':
            assert flags & worker.os.O_DIRECTORY
        descriptors.append(len(descriptors) + 10)
        return descriptors[-1]

    class MemoryFile(io.BytesIO):
        def __init__(self, fd, data=b''):
            super().__init__(data)
            self.fd = fd
        def fileno(self):
            return self.fd
        def close(self):
            if self.fd == 100:
                contents.append(self.getvalue())
            super().close()

    stats = iter([SimpleNamespace(st_mode=stat.S_IFREG, st_size=4 if change == 'copied_size' else 3,
                                  st_mtime_ns=1),
                  SimpleNamespace(st_mode=stat.S_IFREG, st_size=4 if change in ('size', 'copied_size') else 3,
                                  st_mtime_ns=2 if change == 'mtime' else 1)])
    monkeypatch.setattr(worker.os, 'open', fake_open)
    monkeypatch.setattr(worker.os, 'close', closed.append)
    monkeypatch.setattr(worker.os, 'fstat', lambda fd: next(stats))
    monkeypatch.setattr(worker.os, 'fdopen', lambda fd, mode: MemoryFile(fd, b'abc' if mode == 'rb' else b''))
    monkeypatch.setattr(worker.os, 'unlink', removed.append)
    monkeypatch.setattr(worker.tempfile, 'mkstemp', lambda **kwargs: (100, 'private-snapshot'))
    if change:
        with pytest.raises(ValueError, match='changed'):
            with worker.snapshot_file('private', item, heatmap_root=root):
                pytest.fail('changed file must not be exposed')
    else:
        with worker.snapshot_file('private', item, heatmap_root=root) as snapshot:
            assert snapshot == ('private-snapshot', 3)
            assert not removed
    assert contents == [b'abc']
    assert removed == ['private-snapshot']
    assert sorted(closed) == descriptors[:-1]


def test_status_counts_disjoint_current_states(monkeypatch):
    main = sqlite3.connect(':memory:')
    main.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
    main.execute('INSERT INTO nas_metadata VALUES(1,0)')
    main.commit()
    ledger = sqlite3.connect(':memory:')
    ledger.execute('CREATE TABLE nas_schedule(singleton INTEGER)')
    ledger.execute('CREATE TABLE nas_uploads(state TEXT)')
    ledger.executemany('INSERT INTO nas_uploads VALUES(?)',
                   [('pending',), ('retry',), ('missing',), ('success',), ('in_flight',), ('blocked',)])
    ledger.commit()
    connections = iter((main, ledger))
    monkeypatch.setattr(worker.sqlite3, 'connect', lambda *args, **kwargs: next(connections))
    result = read_status('not-used.sqlite', 'not-used')
    assert [result[k] for k in ('pending', 'retry', 'missing', 'in_flight', 'blocked', 'success')] == [1, 1, 1, 1, 1, 1]
    assert result['ready'] is True
    assert result['state'] == 'running'
    assert result['errors'] == ['UPLOAD_FAILED']


def test_fresh_revalidation_observes_commit_during_snapshot():
    uri = 'file:worker_fresh_revalidation?mode=memory&cache=shared'
    db = sqlite3.connect(uri, uri=True)
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.execute('CREATE TABLE epochs(value INTEGER)')
    db.execute('INSERT INTO epochs VALUES(1)')
    db.commit()
    item = SimpleNamespace(event_id=9, record_id=2, source_id=5, kind='overview', source_path='image.jpg')
    readers = []
    @contextmanager
    def reader():
        connection = sqlite3.connect(uri, uri=True)
        readers.append(connection)
        try:
            yield connection
        finally:
            connection.close()
            readers.remove(connection)
    @contextmanager
    def snapshot(candidate):
        assert not readers and not db.in_transaction
        db.execute('UPDATE epochs SET value=2')
        db.commit()
        yield ('image-snapshot.jpg', 10)
    config = {'password': 'fixture', 'enabled_types': {'overview': True}, '_worker': {
        'reader': reader, 'discover': lambda c, cfg: [item], 'allocate_target': lambda c, i: 'p/image.jpg',
        'permit': lambda c, i: c.execute('SELECT value FROM epochs').fetchone()[0],
        'revalidate': lambda c, epoch: c.execute('SELECT value FROM epochs').fetchone()[0] == epoch,
        'snapshot': snapshot}}
    class NoUpload:
        def upload(self, *args):
            pytest.fail('must not upload a stale snapshot')
    result = run_one_batch(db, config, NoUpload(), datetime(2026, 12, 21))
    assert result['pending'] == 1 and result['success'] == 0
    db.close()


def test_interrupted_upload_resumes_with_next_attempt():
    uri = 'file:worker_interrupted?mode=memory&cache=shared'
    db = sqlite3.connect(uri, uri=True)
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.commit()
    item = SimpleNamespace(event_id=11, record_id=2, source_id=6, kind='overview', source_path='image.jpg')
    @contextmanager
    def reader():
        connection = sqlite3.connect(uri, uri=True)
        try:
            yield connection
        finally:
            connection.close()
    @contextmanager
    def snapshot(candidate):
        yield ('snapshot.jpg', 6)
    config = {'password': 'fixture', 'enabled_types': {'overview': True}, '_worker': {
        'reader': reader, 'discover': lambda c, cfg: [item], 'allocate_target': lambda c, i: 'p/image.jpg',
        'permit': lambda c, i: 'permit', 'revalidate': lambda c, p: True, 'snapshot': snapshot}}
    class Crash:
        def upload(self, *args):
            raise SystemExit(1)
    with pytest.raises(SystemExit):
        run_one_batch(db, config, Crash(), datetime(2026, 12, 21))
    assert db.execute('SELECT state, attempt FROM nas_uploads').fetchone() == ('in_flight', 0)
    class Resume:
        def upload(self, local, directory, name, attempt):
            assert attempt == 1
            return SimpleNamespace(remote_name='image_retry1.jpg', bytes_uploaded=6)
    result = run_one_batch(db, config, Resume(), datetime(2026, 12, 21))
    assert result['success'] == 1
    db.close()


def test_history_pause_preserves_ledger_but_new_images_continue():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.commit()
    legacy = SimpleNamespace(event_id=None, record_id=1, source_id=1, generation=0, kind='overview',
                             source_path='old.jpg', request_time=datetime(2026, 12, 20), machine_no='M', glass_id='G')
    new = SimpleNamespace(event_id=1, record_id=2, source_id=2, generation=0, kind='overview',
                          source_path='new.jpg', request_time=datetime(2026, 12, 21), machine_no='M', glass_id='H')
    @contextmanager
    def reader():
        connection = sqlite3.connect(':memory:')
        connection.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
        connection.execute('INSERT INTO nas_metadata VALUES(1,0)')
        connection.commit()
        try:
            yield connection
        finally:
            connection.close()
    @contextmanager
    def snapshot(candidate):
        yield (str(candidate.source_path), 6)
    live = {'history': False}
    class SMB:
        calls = []
        def upload(self, local, directory, name, attempt):
            self.calls.append(name)
            return SimpleNamespace(remote_name=name, bytes_uploaded=6)
    config = {'password': 'fixture', 'history': True, 'enabled_types': {'overview': True}, '_worker': {
        'reader': reader, 'discover': lambda c, cfg: [legacy, new],
        'allocate_target': lambda c, i: 'p/' + str(i.source_path),
        'permit': lambda c, i: 'permit', 'revalidate': lambda c, p: True,
        'snapshot': snapshot, 'history_allowed': lambda: live['history']}}
    smb = SMB()
    assert run_one_batch(db, config, smb, datetime(2026, 12, 21))['success'] == 1
    assert smb.calls == ['new.jpg']
    live['history'] = True
    assert run_one_batch(db, config, smb, datetime(2026, 12, 21))['success'] == 1
    assert smb.calls == ['new.jpg', 'old.jpg']


def test_drain_processes_each_persistent_batch_once_in_order():
    db = sqlite3.connect(':memory:')
    start = datetime(2026, 12, 21)
    init_queue(db, start)
    enqueue_due(db, start + timedelta(minutes=90), 30)
    seen = []
    def run(scheduled_at):
        seen.append(scheduled_at)
        return {'ready': True}
    assert worker._drain_batches(db, run, lambda: False) == 0
    assert seen == ['2026-12-21T00:30:00', '2026-12-21T01:00:00', '2026-12-21T01:30:00']
    assert db.execute('SELECT status FROM nas_batches ORDER BY id').fetchall() == [('done',)] * 3


def test_drain_leaves_unready_batch_pending_and_does_not_skip_to_next():
    db = sqlite3.connect(':memory:')
    start = datetime(2026, 12, 21)
    init_queue(db, start)
    enqueue_due(db, start + timedelta(minutes=60), 30)
    seen = []
    def run(scheduled_at):
        seen.append(scheduled_at)
        return {'ready': False}
    assert worker._drain_batches(db, run, lambda: False) != 0
    assert seen == ['2026-12-21T00:30:00']
    assert db.execute('SELECT status FROM nas_batches ORDER BY id').fetchall() == [('pending',)] * 2


def test_tick_processes_due_batch_using_separate_ledger_and_saved_configuration():
    main = sqlite3.connect(':memory:')
    main.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
    main.execute('INSERT INTO nas_metadata VALUES(1,0)')
    main.commit()
    ledger = sqlite3.connect(':memory:')
    now = datetime(2026, 12, 21, 1)
    init_queue(ledger, now - timedelta(minutes=30))
    @contextmanager
    def reader():
        connection = sqlite3.connect(':memory:')
        connection.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
        connection.execute('INSERT INTO nas_metadata VALUES(1,0)')
        connection.commit()
        try:
            yield connection
        finally:
            connection.close()
    @contextmanager
    def snapshot(candidate):
        yield ('image.jpg', 10)
    item = SimpleNamespace(event_id=1, record_id=1, source_id=1, kind='overview', source_path='image.jpg')
    calls = []
    class SMB:
        def upload(self, path, directory, name, attempt):
            calls.append(name)
            return SimpleNamespace(remote_name=name, bytes_uploaded=10)
    settings = {'password': 'fixture', 'interval_minutes': 30, 'enabled_types': {'overview': True}}
    class DiscoveryResult(list):
        invalid_references = 2
    deps = {'reader': reader, 'discover': lambda c, cfg: DiscoveryResult([item]), 'allocate_target': lambda c, i: 'p/image.jpg',
            'permit': lambda c, i: 'permit', 'revalidate': lambda c, p: True, 'snapshot': snapshot}
    assert worker._process_tick(main, ledger, lambda: settings, lambda c: SMB(), deps, now, lambda: False) == 0
    assert calls == ['image.jpg']
    assert ledger.execute('SELECT status FROM nas_batches').fetchone() == ('done',)
    assert ledger.execute('SELECT last_errors FROM nas_worker_runs').fetchone() == ('["UPLOAD_FAILED"]',)
    assert main.execute("SELECT name FROM sqlite_master WHERE name='nas_uploads'").fetchone() is None


def test_tick_with_uninitialized_tracking_does_not_create_queue():
    main = sqlite3.connect(':memory:')
    ledger = sqlite3.connect(':memory:')
    assert worker._process_tick(main, ledger, lambda: pytest.fail('must not read config'), None,
                                {}, datetime(2026, 12, 21), lambda: False) != 0
    assert ledger.execute("SELECT name FROM sqlite_master WHERE name='nas_schedule'").fetchone() is None


def test_recovery_commits_before_releasing_owner_and_persists_cleanup_status():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE recovery_log(value TEXT)')
    db.commit()
    calls = []

    class State:
        @staticmethod
        def OwnerLocks(path):
            assert path == 'fixture.db'
            return 'locks'

        @staticmethod
        def recover_abandoned(conn, locks):
            assert conn.in_transaction and locks == 'locks'
            conn.execute("INSERT INTO recovery_log VALUES('recovered')")
            return ['held-guard']

        @staticmethod
        def release_owner_guards(conn, guards, *, committed):
            assert not conn.in_transaction and committed and guards == ['held-guard']
            calls.append('released')
            conn.execute("INSERT INTO recovery_log VALUES('cleanup-recorded')")

    worker._recover_tracking(db, 'fixture.db', State)
    assert calls == ['released']
    assert not db.in_transaction
    assert db.execute('SELECT value FROM recovery_log').fetchall() == [('recovered',), ('cleanup-recorded',)]


def test_recovery_failure_rolls_back_without_claiming_success():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE recovery_log(value TEXT)')
    db.commit()
    calls = []

    class State:
        OwnerLocks = staticmethod(lambda path: None)

        @staticmethod
        def recover_abandoned(conn, locks):
            conn.execute("INSERT INTO recovery_log VALUES('not-committed')")
            raise RuntimeError('fixture failure')

        @staticmethod
        def release_owner_guards(conn, guards, *, committed):
            calls.append((guards, committed))

    with pytest.raises(RuntimeError):
        worker._recover_tracking(db, 'fixture.db', State)
    assert calls == [([], False)]
    assert db.execute('SELECT value FROM recovery_log').fetchall() == []


def test_tick_recovers_dead_producer_before_discovering_images():
    import capi_nas_state as state
    from pathlib import Path

    main = sqlite3.connect(':memory:')
    main.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY)')
    state.initialize(main)
    main.commit()
    state.begin_scope(main, str(Path.cwd() / 'old-producer'), 'dead-op',
                      owner_token='owner-one', owner_identity=('1', '2'))
    main.commit()
    ledger = sqlite3.connect(':memory:')
    now = datetime(2026, 12, 21, 1)
    init_queue(ledger, now - timedelta(minutes=30))
    calls = []

    class Guard:
        token = 'owner-one'
        def remove_owned(self):
            calls.append('remove')
        def close(self):
            calls.append('close')

    class Locks:
        def acquire_existing(self, token, identity):
            assert token == 'owner-one' and identity == ('1', '2')
            return Guard()

    adapter = SimpleNamespace(OwnerLocks=lambda path: Locks(),
                              recover_abandoned=state.recover_abandoned,
                              release_owner_guards=state.release_owner_guards)
    @contextmanager
    def reader():
        yield main

    def discover_after_recovery(conn, settings):
        assert conn.execute("SELECT active FROM nas_scope_operations WHERE op_id='dead-op'").fetchone() == (0,)
        return []

    deps = {'reader': reader, 'discover': discover_after_recovery,
            'allocate_target': lambda conn, item: None, 'permit': lambda conn, item: None,
            'revalidate': lambda conn, permit: False, 'snapshot': lambda item: None,
            'recover': lambda: worker._recover_tracking(main, 'fixture.db', adapter)}
    settings = {'password': 'fixture', 'interval_minutes': 30, 'enabled_types': {'overview': True}}
    assert worker._process_tick(main, ledger, lambda: settings, lambda settings: object(), deps, now, lambda: False) == 0
    assert calls == ['remove', 'close']
    assert main.execute("SELECT active FROM nas_scope_operations WHERE op_id='dead-op'").fetchone() == (0,)


def test_tick_recovery_failure_is_visible_and_does_not_run_batch():
    main = sqlite3.connect(':memory:')
    main.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
    main.execute('INSERT INTO nas_metadata VALUES(1,0)')
    main.commit()
    ledger = sqlite3.connect(':memory:')
    calls = []

    def failed_recovery():
        raise RuntimeError('fixture-secret')

    result = worker._process_tick(main, ledger, lambda: {'interval_minutes': 30},
                                  lambda settings: calls.append('network'),
                                  {'recover': failed_recovery}, datetime(2026, 12, 21), lambda: False)
    assert result != 0 and calls == []
    assert ledger.execute('SELECT code FROM nas_control_errors WHERE singleton=1').fetchone() == ('TRACKING_FAILED',)


def test_upload_queue_orders_older_records_before_recent_and_unknown_last():
    db = sqlite3.connect(':memory:')
    db.execute('''CREATE TABLE nas_uploads(id INTEGER,event_id INTEGER,record_id INTEGER,source_id INTEGER,
        kind TEXT,source_path TEXT,target TEXT,attempt INTEGER,generation INTEGER,request_time TEXT,
        machine_no TEXT,glass_id TEXT,state TEXT)''')
    db.executemany('INSERT INTO nas_uploads VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)', [
        (1, 1, 10, 1, 'overview', 'new', 'p/new', 0, 0, '2026-12-21T00:00:00', 'M', 'G', 'pending'),
        (2, None, 2, 2, 'overview', 'old', 'p/old', 0, 0, '2026-12-20T00:00:00', 'M', 'G', 'retry'),
        (3, 3, 1, 3, 'overview', 'unknown', 'p/u', 0, 0, None, 'M', 'G', 'pending')])
    assert [row[0] for row in worker._pending_rows(db)] == [2, 1, 3]


def test_target_conflict_does_not_block_other_images():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.commit()
    candidates = [SimpleNamespace(event_id=n, record_id=n, source_id=n, kind='overview', source_path=f'{n}.jpg')
                  for n in (1, 2)]
    @contextmanager
    def reader():
        connection = sqlite3.connect(':memory:')
        connection.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
        connection.execute('INSERT INTO nas_metadata VALUES(1,0)')
        connection.commit()
        try:
            yield connection
        finally:
            connection.close()
    @contextmanager
    def snapshot(candidate):
        yield (str(candidate.source_path), 6)
    def allocate(connection, item):
        if item.record_id == 1:
            raise ValueError('conflict fixture-secret')
        return 'p/2.jpg'
    class SMB:
        def upload(self, path, directory, name, attempt):
            return SimpleNamespace(remote_name=name, bytes_uploaded=6)
    config = {'password': 'fixture', 'enabled_types': {'overview': True}, '_worker': {
        'reader': reader, 'discover': lambda c, cfg: candidates, 'allocate_target': allocate,
        'permit': lambda c, i: 'permit', 'revalidate': lambda c, p: True, 'snapshot': snapshot}}
    result = run_one_batch(db, config, SMB(), datetime(2026, 12, 21))
    assert result['success'] == 1 and 'fixture-secret' not in repr(result)
    assert db.execute('SELECT state FROM nas_uploads ORDER BY record_id').fetchall() == [('blocked',), ('success',)]


def test_unknown_station_or_facility_is_rejected_even_with_saved_config():
    class Config:
        @staticmethod
        def defaults(hostname, facility):
            raise ValueError('unknown station')
    with pytest.raises(ValueError):
        worker._station_defaults(Config, 'unknown', 'MOD1')


def test_legacy_index_progress_is_bounded_and_errors_are_visible():
    calls = []
    def page():
        calls.append(1)
        return False
    assert worker._advance_legacy(page, limit=3, clock=lambda: 0) is False
    assert len(calls) == 3
    def failed():
        raise ValueError('fixture-secret')
    with pytest.raises(ValueError):
        worker._advance_legacy(failed, limit=3, clock=lambda: 0)


def test_invalid_legacy_references_are_reported_without_disabling_valid_events():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE nas_legacy_scan_errors(singleton INTEGER, invalid_count INTEGER)')
    db.execute('INSERT INTO nas_legacy_scan_errors VALUES(1,2)')
    assert worker._legacy_warning(db) is True


def test_log_rotation_keeps_three_days_without_touching_ledger_or_logging_secrets():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE state(status TEXT, attempt INTEGER, generation INTEGER)')
    db.executemany('INSERT INTO state VALUES(?,?,?)', [('pending', 3, 5), ('success', 1, 2)])
    files = {f'nas-2026-12-{day}.log': 'safe\n' for day in ('17', '18', '19', '20')}
    def append(name, text):
        files[name] = files.get(name, '') + text
    worker._rotate_log_data(datetime(2026, 12, 21, 12), ['NETWORK_ERROR', 'fixture-secret'],
                            lambda: list(files), files.pop, append)
    assert sorted(files) == [
        'nas-2026-12-19.log', 'nas-2026-12-20.log', 'nas-2026-12-21.log']
    content = files['nas-2026-12-21.log']
    assert 'NETWORK_ERROR' in content and 'fixture-secret' not in content
    assert db.execute('SELECT * FROM state ORDER BY status').fetchall() == [('pending', 3, 5), ('success', 1, 2)]


def test_real_discovery_and_state_permit_feed_worker_with_fake_transport():
    import capi_nas_discovery as discovery
    import capi_nas_state as state
    from pathlib import Path
    uri = 'file:worker_real_state?mode=memory&cache=shared'
    main = sqlite3.connect(uri, uri=True)
    main.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY,request_time TEXT,machine_no TEXT,glass_id TEXT)')
    main.execute('CREATE TABLE image_results(id INTEGER PRIMARY KEY,record_id INTEGER,heatmap_path TEXT)')
    state.initialize(main)
    main.execute('UPDATE nas_metadata SET tracking_failed=0')
    main.execute("INSERT INTO nas_category_epochs VALUES('overview',1,0)")
    main.execute("INSERT INTO inference_records VALUES(1,'2026-12-21 08:02:03','M01','PID')")
    root = Path.cwd()
    source = str(root / 'fake-image.png')
    main.execute('INSERT INTO image_results VALUES(1,1,?)', (source,))
    state.begin_scope(main, str(root), 'op')
    event = state.record_event(main, 1, 0, 'overview', 1)
    state.record_artifact(main, event, str(root), 'op', source)
    state.finish_scope(main, str(root), 'op')
    main.commit()
    ledger = sqlite3.connect(':memory:')
    @contextmanager
    def reader():
        connection = sqlite3.connect(uri, uri=True)
        try:
            yield connection
        finally:
            connection.close()
    @contextmanager
    def snapshot(candidate):
        yield ('fake-snapshot.png', 6)
    class SMB:
        calls = []
        def upload(self, path, directory, name, attempt):
            self.calls.append((directory, name, attempt))
            return SimpleNamespace(remote_name=name, bytes_uploaded=6)
    settings = {'password': 'fixture', 'enabled_types': {'overview': True}, '_worker': {
        'ledger': ledger, 'reader': reader,
        'discover': lambda c, cfg: discovery.discover(c, heatmap_root=root, history=False, enabled={'overview'}),
        'allocate_target': discovery.allocate_target,
        'permit': lambda c, item: state.snapshot_permit(c, item.event_id, str(item.source_path)),
        'revalidate': state.snapshot_still_valid, 'snapshot': snapshot}}
    smb = SMB()
    result = run_one_batch(main, settings, smb, datetime(2026, 12, 21))
    assert result['success'] == 1
    assert smb.calls == [('20261221/M01/PID', 'fake-image.png', 0)]
    main.close()


def test_missing_not_retried_forever_and_retry_caps_at_budget_with_requeue():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE nas_metadata(singleton INTEGER, tracking_failed INTEGER)')
    db.execute('INSERT INTO nas_metadata VALUES(1,0)')
    db.commit()
    items = [
        SimpleNamespace(event_id=1, record_id=1, source_id=1, kind='overview', source_path='gone.jpg', ai_judgment='NG'),
        SimpleNamespace(event_id=2, record_id=2, source_id=2, kind='overview', source_path='flaky.jpg', ai_judgment='NG'),
    ]
    snapshot_calls = []

    @contextmanager
    def reader():
        yield db

    @contextmanager
    def snapshot(item):
        snapshot_calls.append(item.record_id)
        if item.record_id == 1:
            raise FileNotFoundError()
        yield str(item.source_path), 6

    class AlwaysNetFailSMB:
        def upload(self, path, directory, name, attempt):
            raise type('NetErr', (RuntimeError,), {'category': 'network timeout'})()

    ledger = sqlite3.connect(':memory:')
    config = {'password': 'fixture', 'enabled_types': {'overview': True}, '_worker': {
        'ledger': ledger, 'reader': reader, 'discover': lambda c, cfg: items,
        'allocate_target': lambda c, i: f'p/{i.source_path}',
        'permit': lambda c, i: 'permit', 'revalidate': lambda c, p: True,
        'snapshot': snapshot,
    }}

    # Batch 1: record 1 -> missing, record 2 -> retry (attempt=1)
    first = run_one_batch(db, config, AlwaysNetFailSMB(), datetime(2026, 12, 21, 10, 0))
    assert first['missing'] == 1 and first['retry'] == 1
    assert snapshot_calls == [1, 2]

    # Batches 2..5: record 1 (missing) must NOT be retried; record 2 hits retry_budget (5) -> blocked.
    for minute in (1, 2, 3, 4):
        res = run_one_batch(db, config, AlwaysNetFailSMB(), datetime(2026, 12, 21, 10, minute))
    assert snapshot_calls.count(1) == 1
    assert res['blocked'] == 1
    rows = ledger.execute('SELECT record_id,state,attempt,last_error FROM nas_uploads ORDER BY record_id').fetchall()
    assert rows == [
        (1, 'missing', 0, 'SOURCE_MISSING'),
        (2, 'blocked', worker._MAX_RETRY_ATTEMPTS, 'NETWORK_ERROR'),
    ]

    # Batch 6: neither missing nor blocked is attempted automatically.
    before = len(snapshot_calls)
    sixth = run_one_batch(db, config, AlwaysNetFailSMB(), datetime(2026, 12, 21, 10, 5))
    assert len(snapshot_calls) == before and sixth['errors'] == []

    # Manual requeue moves both back into active queue WITHOUT resetting attempt count.
    requeued = worker._requeue_failed_items(ledger, datetime(2026, 12, 21, 10, 6))
    assert requeued == 2
    after_requeue = ledger.execute('SELECT record_id,state,attempt,retry_budget FROM nas_uploads ORDER BY record_id').fetchall()
    assert after_requeue == [
        (1, 'pending', 0, worker._MAX_RETRY_ATTEMPTS),
        (2, 'retry', worker._MAX_RETRY_ATTEMPTS, worker._MAX_RETRY_ATTEMPTS * 2),
    ]


def test_read_status_reports_heartbeat_next_run_cumulative_success_and_issues(monkeypatch):
    main = sqlite3.connect(':memory:')
    main.execute('CREATE TABLE nas_metadata(singleton INTEGER,tracking_failed INTEGER)')
    main.execute('INSERT INTO nas_metadata VALUES(1,0)')
    main.execute('CREATE TABLE nas_legacy_scan(singleton INTEGER,stage INTEGER,cursor INTEGER,end_id INTEGER)')
    main.execute('INSERT INTO nas_legacy_scan VALUES(1,2,50,100)')
    main.execute('CREATE TABLE nas_legacy_scan_errors(singleton INTEGER,invalid_count INTEGER)')
    main.execute('INSERT INTO nas_legacy_scan_errors VALUES(1,0)')
    main.commit()

    ledger = sqlite3.connect(':memory:')
    init_queue(ledger, datetime(2026, 12, 21, 10, 0))
    ledger.execute('UPDATE nas_schedule SET interval_minutes=30 WHERE singleton=1')
    worker._ensure_ledger_schema(ledger)
    worker._record_run(ledger, datetime(2026, 12, 21, 10, 0), 0, ['NETWORK_ERROR'])
    worker._record_tick(ledger, datetime(2026, 12, 21, 10, 12))
    ledger.executemany(
        '''INSERT INTO nas_uploads(identity,event_id,record_id,source_id,kind,source_path,target,
           state,attempt,last_error,updated_at,request_time,machine_no,glass_id)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
        [
            ('id1', 1, 10, 1, 'overview', 'a.jpg', 'p/a.jpg', 'success', 0, '', '2026-12-21T09:30:00', '2026-12-21 09:00:00', 'CAPI01', 'G1'),
            ('id2', 2, 11, 2, 'tile', 'b.jpg', 'p/b.jpg', 'success', 0, '', '2026-12-21T09:30:00', '2026-12-21 09:01:00', 'CAPI01', 'G2'),
            ('id3', 3, 12, 3, 'within', 'c.png', 'p/c.png', 'blocked', 5, 'NETWORK_ERROR', '2026-12-21T10:00:00', '2026-12-21 09:50:00', 'CAPI02', 'G3'),
        ],
    )
    ledger.commit()

    connections = iter((main, ledger))
    monkeypatch.setattr(worker.sqlite3, 'connect', lambda *args, **kwargs: next(connections))
    res = read_status(
        'not-used.sqlite', 'not-used',
        config={'enabled': True, 'password_configured': True, 'interval_minutes': 30},
        now=datetime(2026, 12, 21, 10, 13),
    )
    assert res['ready'] is True
    assert res['state'] == 'degraded'
    assert res['success'] == 2
    assert res['last_batch_success'] == 0
    assert res['blocked'] == 1
    assert res['last_tick'] == '2026-12-21T10:12:00'
    assert res['next_run'] == '2026-12-21T10:30:00'
    assert res['legacy_scan'] == {'stage': 2, 'total_stages': 5, 'done': False, 'invalid_count': 0}
    assert len(res['recent_issues']) == 1
    assert res['recent_issues'][0]['glass_id'] == 'G3'
    assert res['recent_issues'][0]['error'] == 'NETWORK_ERROR'
