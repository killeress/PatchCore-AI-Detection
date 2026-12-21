"""NAS queue and safe worker controls. Never initialize the main DB baseline."""
import argparse
from contextlib import closing, contextmanager
import copy
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import re
import socket
import sqlite3
import stat
import tempfile
import time
from types import SimpleNamespace


def _copy_snapshot(source, destination):
    total = 0
    while True:
        chunk = source.read(1024 * 1024)
        if not chunk:
            return total
        destination.write(chunk)
        total += len(chunk)


def _secure_open_supported():
    return (os.name == 'posix' and os.open in os.supports_dir_fd and
            bool(getattr(os, 'O_NOFOLLOW', 0)) and bool(getattr(os, 'O_DIRECTORY', 0)))


def _open_snapshot_source(heatmap_root, source_path):
    if not _secure_open_supported():
        raise NotImplementedError('Secure snapshot open is unavailable')
    root = Path(heatmap_root).resolve()
    source = Path(source_path)
    if not source.is_absolute() or '..' in source.parts:
        raise ValueError('Unsafe source path')
    try:
        relative = source.relative_to(root)
    except ValueError as exc:
        raise ValueError('Source is outside heatmap root') from exc
    if not relative.parts:
        raise ValueError('Source is not a file beneath heatmap root')

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0)
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, 'O_CLOEXEC', 0) | getattr(os, 'O_NONBLOCK', 0)
    directory_fd = os.open(root.anchor, directory_flags)
    try:
        for component in root.parts[1:] + relative.parts[:-1]:
            next_fd = os.open(component, directory_flags, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = next_fd
        return os.open(relative.parts[-1], file_flags, dir_fd=directory_fd)
    finally:
        os.close(directory_fd)


@contextmanager
def snapshot_file(private_dir, item, *, heatmap_root):
    """Copy a regular source into a private file without holding a DB reader."""
    source_fd = _open_snapshot_source(heatmap_root, item.source_path)
    path = None
    try:
        before = os.fstat(source_fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('Source is not a regular file')
        fd, path = tempfile.mkstemp(prefix='nas-image-', dir=private_dir)
        with os.fdopen(source_fd, 'rb') as source, os.fdopen(fd, 'wb') as destination:
            source_fd = None
            size = _copy_snapshot(source, destination)
            after = os.fstat(source.fileno())
            if (before.st_size != size or before.st_size != after.st_size or
                    before.st_mtime_ns != after.st_mtime_ns):
                raise ValueError('Source changed during snapshot')
        yield path, size
    finally:
        if source_fd is not None:
            os.close(source_fd)
        if path is not None:
            os.unlink(path)


def init_queue(conn, start):
    """Initialize/recover the queue; caller must hold the exclusive worker lock."""
    if conn.in_transaction:
        raise ValueError('Queue initialization requires a clean connection')
    try:
        conn.execute('BEGIN IMMEDIATE')
        conn.execute('''CREATE TABLE IF NOT EXISTS nas_batches (
            id INTEGER PRIMARY KEY AUTOINCREMENT, scheduled_at TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL DEFAULT 'pending')''')
        conn.execute('''CREATE TABLE IF NOT EXISTS nas_schedule (
            singleton INTEGER PRIMARY KEY CHECK(singleton=1), boundary TEXT NOT NULL,
            interval_minutes INTEGER)''')
        conn.execute('INSERT OR IGNORE INTO nas_schedule VALUES(1, ?, NULL)', (start.isoformat(),))
        conn.execute("UPDATE nas_batches SET status='pending' WHERE status='running'")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def enqueue_due(conn, now, interval_minutes=30):
    if type(interval_minutes) is not int or interval_minutes <= 0:
        raise ValueError('Invalid NAS interval')
    if conn.in_transaction:
        raise ValueError('Scheduling requires a clean connection')
    try:
        conn.execute('BEGIN IMMEDIATE')
        row = conn.execute('SELECT boundary, interval_minutes FROM nas_schedule WHERE singleton=1').fetchone()
        if row is None:
            raise ValueError('NAS queue is not initialized')
        boundary = datetime.fromisoformat(row[0])
        old_interval = row[1] or interval_minutes
        step = timedelta(minutes=old_interval)
        count = 0
        while boundary + step <= now:
            boundary += step
            cursor = conn.execute('INSERT OR IGNORE INTO nas_batches(scheduled_at) VALUES (?)',
                                  (boundary.isoformat(),))
            count += cursor.rowcount
        # A changed interval takes effect when the new setting is observed.
        if row[1] is not None and row[1] != interval_minutes:
            boundary = now
        conn.execute('UPDATE nas_schedule SET boundary=?, interval_minutes=? WHERE singleton=1',
                     (boundary.isoformat(), interval_minutes))
        conn.commit()
        return count
    except BaseException:
        conn.rollback()
        raise


def _drain_batches(ledger, run_batch, stop_requested):
    while not stop_requested():
        row = ledger.execute("SELECT id,scheduled_at FROM nas_batches WHERE status='pending' ORDER BY id LIMIT 1").fetchone()
        if row is None:
            return 0
        ledger.execute("UPDATE nas_batches SET status='running' WHERE id=?", (row[0],))
        ledger.commit()
        try:
            result = run_batch(row[1])
        except Exception:
            result = {'ready': False}
        if not result.get('ready'):
            ledger.execute("UPDATE nas_batches SET status='pending' WHERE id=?", (row[0],))
            ledger.commit()
            return 1
        if stop_requested():
            ledger.execute("UPDATE nas_batches SET status='pending' WHERE id=?", (row[0],))
            ledger.commit()
            return 0
        ledger.execute("UPDATE nas_batches SET status='done' WHERE id=?", (row[0],))
        ledger.commit()
    return 0


def _process_tick(main_db, ledger, config_loader, smb_factory, deps, now, stop_requested):
    if not _tracking_ok(main_db):
        return 1
    recovery = deps.get('recover')
    if callable(recovery):
        try:
            recovery()
        except Exception:
            # Do not log the exception: it may contain local paths or credentials.
            try:
                ledger.execute('''CREATE TABLE IF NOT EXISTS nas_control_errors (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1), code TEXT NOT NULL)''')
                ledger.execute("INSERT OR REPLACE INTO nas_control_errors VALUES(1,'TRACKING_FAILED')")
                ledger.commit()
            except sqlite3.Error:
                ledger.rollback()
            return 1
    settings = config_loader()
    init_queue(ledger, now)
    enqueue_due(ledger, now, settings.get('interval_minutes', 30))

    def run_batch(scheduled_at):
        settings = config_loader()
        options = dict(deps, ledger=ledger, stop_requested=stop_requested)
        config = dict(settings, _worker=options)
        smb = smb_factory(settings) if settings.get('enabled', True) else None
        return run_one_batch(main_db, config, smb, now)

    return _drain_batches(ledger, run_batch, stop_requested)


def _tracking_ok(conn):
    try:
        row = conn.execute('SELECT tracking_failed FROM nas_metadata WHERE singleton=1').fetchone()
        return row is not None and row[0] == 0
    except sqlite3.Error:
        return False


def _recover_tracking(conn, db_path, state):
    """Recover proven-dead producers while retaining their locks until commit."""
    if conn.in_transaction:
        raise ValueError('NAS recovery requires a clean connection')
    guards = []
    committed = False
    try:
        conn.execute('BEGIN IMMEDIATE')
        guards = state.recover_abandoned(conn, state.OwnerLocks(db_path))
        conn.commit()
        committed = True
    except BaseException:
        conn.rollback()
        raise
    finally:
        try:
            state.release_owner_guards(conn, guards, committed=committed)
            if conn.in_transaction:
                conn.commit()
        except BaseException:
            conn.rollback()
            raise


def _upload_error(exc):
    category = getattr(exc, 'category', '')
    if category in ('auth', 'auth not configured', 'invalid credentials'):
        return 'AUTH_FAILED'
    if category in ('network', 'network timeout', 'network unavailable'):
        return 'NETWORK_ERROR'
    if category == 'permission':
        return 'PERMISSION_DENIED'
    if category == 'size mismatch':
        return 'SIZE_MISMATCH'
    if category == 'local file unavailable':
        return 'SOURCE_MISSING'
    return 'UPLOAD_FAILED'


def _pending_rows(ledger):
    return ledger.execute('''SELECT id,event_id,record_id,source_id,kind,source_path,target,attempt,
                          generation,request_time,machine_no,glass_id FROM nas_uploads
                          WHERE state IN ('pending','retry','missing')
                          ORDER BY request_time IS NULL,request_time,record_id,id''').fetchall()


def run_one_batch(conn, config, smb, now):
    """Process injected candidates. Caller owns the independent worker lock.

    `_worker` must supply reader (context manager creating a fresh connection),
    discover, allocate_target, permit, revalidate and snapshot (context manager
    yielding a private snapshot path and its size).
    """
    if not _tracking_ok(conn):
        return {'ready': False, 'errors': ['TRACKING_FAILED']}
    deps = config.get('_worker')
    if not isinstance(deps, dict) or not all(callable(deps.get(k)) for k in
            ('reader', 'discover', 'allocate_target', 'permit', 'revalidate', 'snapshot')):
        return {'ready': False, 'errors': ['SCHEDULER_UNAVAILABLE']}
    ledger = deps.get('ledger', conn)
    if conn.in_transaction or ledger.in_transaction:
        return {'ready': False, 'errors': ['DB_UNAVAILABLE']}
    settings = copy.deepcopy({k: v for k, v in config.items() if k != '_worker'})
    result = {'ready': True, 'success': 0, 'pending': 0, 'retry': 0, 'missing': 0, 'errors': []}
    try:
        with deps['reader']() as reader:
            if not _tracking_ok(reader):
                return {'ready': False, 'errors': ['TRACKING_FAILED']}
            discovered = deps['discover'](reader, settings)
            if getattr(discovered, 'invalid_references', 0):
                result['errors'].append('UPLOAD_FAILED')
            if getattr(discovered, 'tracking_anomalies', 0):
                result['errors'].append('TRACKING_FAILED')
            candidates = list(discovered)
        ledger.execute('BEGIN IMMEDIATE')
        ledger.execute('''CREATE TABLE IF NOT EXISTS nas_uploads (
            id INTEGER PRIMARY KEY AUTOINCREMENT, identity TEXT NOT NULL UNIQUE,
            event_id INTEGER, record_id INTEGER NOT NULL, source_id INTEGER NOT NULL,
            kind TEXT NOT NULL, source_path TEXT NOT NULL, target TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'pending', attempt INTEGER NOT NULL DEFAULT 0,
            remote_name TEXT, bytes_uploaded INTEGER, generation INTEGER NOT NULL DEFAULT 0,
            request_time TEXT, machine_no TEXT, glass_id TEXT)''')
        ledger.execute('''CREATE TABLE IF NOT EXISTS nas_worker_runs (
            singleton INTEGER PRIMARY KEY CHECK(singleton=1), last_run TEXT,
            last_success INTEGER NOT NULL, last_errors TEXT NOT NULL DEFAULT '[]')''')
        # A previous process may have crashed after put; never reuse that name.
        ledger.execute("UPDATE nas_uploads SET state='retry',attempt=attempt+1 WHERE state='in_flight'")
        for item in candidates:
            if (item.event_id is None and not settings.get('history')) or not settings.get('enabled_types', {}).get(item.kind, False):
                continue
            identity = json.dumps([item.event_id, item.record_id, item.source_id, item.kind,
                                   str(item.source_path)], ensure_ascii=True, separators=(',', ':'))
            if ledger.execute('SELECT 1 FROM nas_uploads WHERE identity=?', (identity,)).fetchone():
                continue
            ledger.execute('SAVEPOINT nas_candidate')
            try:
                target = deps['allocate_target'](ledger, item)
                candidate_state = 'pending'
            except ValueError:
                ledger.execute('ROLLBACK TO SAVEPOINT nas_candidate')
                target = ''
                candidate_state = 'blocked'
                result['errors'].append('UPLOAD_FAILED')
            finally:
                ledger.execute('RELEASE SAVEPOINT nas_candidate')
            requested = getattr(item, 'request_time', None)
            ledger.execute('''INSERT INTO nas_uploads(identity,event_id,record_id,source_id,kind,source_path,target,
                         generation,request_time,machine_no,glass_id,state) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)''',
                         (identity, item.event_id, item.record_id, item.source_id,
                          item.kind, str(item.source_path), target, getattr(item, 'generation', 0),
                          requested.isoformat() if requested else None,
                          getattr(item, 'machine_no', None), getattr(item, 'glass_id', None), candidate_state))
        ledger.commit()
        if not settings.get('enabled', True) or not settings.get('password'):
            counts = dict(ledger.execute("SELECT state,count(*) FROM nas_uploads "
                                         "WHERE state IN ('pending','retry','missing') GROUP BY state"))
            result.update({state: counts.get(state, 0) for state in ('pending', 'retry', 'missing')})
            result['errors'].append('WAITING_CONFIG')
            _record_run(ledger, now, 0, result['errors'])
            return result
        rows = _pending_rows(ledger)
        for row in rows:
            item = SimpleNamespace(event_id=row[1], record_id=row[2], source_id=row[3],
                                   kind=row[4], source_path=Path(row[5]), generation=row[8],
                                   request_time=datetime.fromisoformat(row[9]) if row[9] else None,
                                   machine_no=row[10], glass_id=row[11])
            if not settings.get('enabled_types', {}).get(item.kind, False):
                continue
            if item.event_id is None and (not settings.get('history') or
                    (callable(deps.get('history_allowed')) and not deps['history_allowed']())):
                continue
            if callable(deps.get('stop_requested')) and deps['stop_requested']():
                break
            with deps['reader']() as reader:
                if not _tracking_ok(reader):
                    result['ready'] = False
                    result['errors'].append('TRACKING_FAILED')
                    break
                permit = deps['permit'](reader, item)
            if permit is None:
                continue
            snapshot_started = False
            try:
                with deps['snapshot'](item) as (local_path, size):
                    snapshot_started = True
                    with deps['reader']() as reader:
                        if not _tracking_ok(reader):
                            result['ready'] = False
                            result['errors'].append('TRACKING_FAILED')
                            break
                        valid = deps['revalidate'](reader, permit)
                    if not valid:
                        continue
                    target = row[6].replace('\\', '/')
                    directory, separator, name = target.rpartition('/')
                    if not separator or not name:
                        raise ValueError('Invalid target')
                    with deps['reader']() as reader:
                        if not _tracking_ok(reader):
                            result['ready'] = False
                            result['errors'].append('TRACKING_FAILED')
                            break
                        valid = deps['revalidate'](reader, permit)
                    if not valid:
                        continue
                    ledger.execute("UPDATE nas_uploads SET state='in_flight' WHERE id=?", (row[0],))
                    ledger.commit()
                    try:
                        uploaded = smb.upload(local_path, directory, name, row[7])
                        stem, ext = os.path.splitext(name)
                        suffix = ('_retry' + str(row[7])) if row[7] else ''
                        names = {stem + suffix + ext}
                        if ext.lower() == '.png':
                            names.add(stem + '_png' + suffix + '.jpg')
                        if (uploaded.remote_name not in names or type(uploaded.bytes_uploaded) is not int or
                                uploaded.bytes_uploaded < 0 or
                                (uploaded.remote_name == stem + suffix + ext and uploaded.bytes_uploaded != size)):
                            raise ValueError('Invalid upload result')
                    except Exception as exc:
                        if getattr(exc, 'category', '') in ('conflict', 'directory conflict', 'invalid name',
                                                           'invalid path', 'invalid local path', 'invalid command argument'):
                            ledger.execute("UPDATE nas_uploads SET state='blocked' WHERE id=?", (row[0],))
                        else:
                            ledger.execute("UPDATE nas_uploads SET state='retry',attempt=attempt+1 WHERE id=?", (row[0],))
                            result['retry'] += 1
                        ledger.commit()
                        result['errors'].append(_upload_error(exc))
                        continue
                    ledger.execute("UPDATE nas_uploads SET state='success',remote_name=?,bytes_uploaded=? WHERE id=?",
                                 (uploaded.remote_name, uploaded.bytes_uploaded, row[0]))
                    ledger.commit()
                    result['success'] += 1
            except FileNotFoundError:
                if snapshot_started:
                    result['errors'].append('UPLOAD_FAILED')
                else:
                    ledger.execute("UPDATE nas_uploads SET state='missing' WHERE id=?", (row[0],))
                    ledger.commit()
                    result['missing'] += 1
                    result['errors'].append('SOURCE_MISSING')
        result['pending'] = ledger.execute("SELECT count(*) FROM nas_uploads WHERE state='pending'").fetchone()[0]
        _record_run(ledger, now, result['success'], result['errors'])
        return result
    except Exception:
        ledger.rollback()
        return {'ready': False, 'errors': ['UPLOAD_FAILED']}


_ERROR_CODES = frozenset(('WAITING_CONFIG', 'TRACKING_FAILED', 'DB_UNAVAILABLE', 'SCHEDULER_UNAVAILABLE',
                          'AUTH_FAILED', 'NETWORK_ERROR', 'PERMISSION_DENIED', 'SOURCE_MISSING',
                          'SIZE_MISMATCH', 'UPLOAD_FAILED'))


def _rotate_log_data(now, codes, list_names, remove, append):
    cutoff = now.date() - timedelta(days=2)
    for name in list_names():
        match = re.fullmatch(r'nas-(\d{4}-\d{2}-\d{2})\.log', name)
        if not match:
            continue
        try:
            date = datetime.strptime(match.group(1), '%Y-%m-%d').date()
        except ValueError:
            continue
        if date < cutoff:
            remove(name)
    safe = [code for code in codes if isinstance(code, str) and code in _ERROR_CODES]
    append('nas-' + now.strftime('%Y-%m-%d') + '.log',
           now.isoformat(timespec='seconds') + ' ' + (' '.join(dict.fromkeys(safe)) or 'TICK') + '\n')


def _log_tick(directory, now, codes):
    path, dirfd, _ = directory
    kwargs = {'dir_fd': dirfd} if dirfd is not None else {}
    def target(name):
        return name if dirfd is not None else path / name
    def remove(name):
        try:
            info = os.stat(target(name), follow_symlinks=False, **kwargs)
            if stat.S_ISREG(info.st_mode):
                os.unlink(target(name), **kwargs)
        except FileNotFoundError:
            pass
    def append(name, text):
        fd = os.open(target(name), os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0),
                     0o600, **kwargs)
        try:
            _check_private_file(fd)
            with os.fdopen(fd, 'a', encoding='utf-8') as stream:
                fd = None
                stream.write(text)
        finally:
            if fd is not None:
                os.close(fd)
    _rotate_log_data(now, codes, lambda: os.listdir(dirfd if dirfd is not None else path), remove, append)


def _record_run(conn, now, count, errors):
    safe = list(dict.fromkeys(code for code in errors if code in _ERROR_CODES))
    conn.execute('''INSERT INTO nas_worker_runs VALUES(1,?,?,?) ON CONFLICT(singleton)
                    DO UPDATE SET last_run=excluded.last_run,last_success=excluded.last_success,
                    last_errors=excluded.last_errors''',
                 (now.isoformat(), count, json.dumps(safe)))
    conn.commit()


def read_status(db_path, private_dir):
    result = {'ready': False, 'last_run': None, 'success': 0, 'pending': 0,
              'retry': 0, 'missing': 0, 'errors': ['SCHEDULER_UNAVAILABLE']}
    try:
        uri = Path(db_path).resolve().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(uri, uri=True)) as main_db:
            if not _tracking_ok(main_db):
                result['errors'] = ['TRACKING_FAILED']
    except (OSError, sqlite3.Error, ValueError):
        result['errors'] = ['DB_UNAVAILABLE']
        return result
    try:
        ledger_uri = (Path(private_dir) / 'worker.sqlite3').resolve().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(ledger_uri, uri=True)) as ledger:
            if ledger.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='nas_schedule'").fetchone():
                result['ready'] = result['errors'] != ['TRACKING_FAILED']
                if result['ready']:
                    result['errors'] = []
            try:
                for state, count in ledger.execute('SELECT state,count(*) FROM nas_uploads GROUP BY state'):
                    if state in ('pending', 'retry', 'missing'):
                        result[state] += count
                    elif state == 'in_flight':
                        result['retry'] += count
                    elif state == 'blocked':
                        result['errors'].append('UPLOAD_FAILED')
            except sqlite3.Error:
                pass
            try:
                row = ledger.execute('SELECT last_run,last_success,last_errors FROM nas_worker_runs WHERE singleton=1').fetchone()
                if row:
                    if row[0] is None or isinstance(row[0], str):
                        result['last_run'] = row[0]
                    if type(row[1]) is int and row[1] >= 0:
                        result['success'] = row[1]
                    errors = json.loads(row[2])
                    if isinstance(errors, list):
                        result['errors'].extend(code for code in errors if isinstance(code, str) and code in _ERROR_CODES)
            except (sqlite3.Error, ValueError, TypeError):
                pass
            try:
                row = ledger.execute('SELECT code FROM nas_control_errors WHERE singleton=1').fetchone()
                if row and row[0] in _ERROR_CODES:
                    result['errors'].append(row[0])
            except sqlite3.Error:
                pass
            result['errors'] = list(dict.fromkeys(result['errors']))
    except (OSError, sqlite3.Error, ValueError):
        pass
    return result


def quiesce(request_stop, lock, timeout, clock=time.monotonic, sleep=time.sleep):
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError('Invalid timeout')
    request_stop()
    deadline = clock() + timeout
    while True:
        if lock.acquire():
            lock.release()
            return 0
        remaining = deadline - clock()
        if remaining <= 0:
            return 1
        sleep(min(0.1, remaining))


class _WorkerLock:
    def __init__(self, directory):
        self.path, self.dirfd, _ = directory
        self.fd = None

    def acquire(self):
        import fcntl
        if self.fd is None:
            name = 'worker.lock'
            flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0)
            self.fd = os.open(name if self.dirfd is not None else self.path / name,
                              flags, 0o600, **({'dir_fd': self.dirfd} if self.dirfd is not None else {}))
            _check_private_file(self.fd)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def release(self):
        import fcntl
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def _check_private_file(fd):
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or
            (os.name == 'posix' and (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077))):
        raise PermissionError('Insecure NAS control file')


def _marker(directory, create):
    path, dirfd, _ = directory
    name = 'worker.stop'
    target = name if dirfd is not None else path / name
    kwargs = {'dir_fd': dirfd} if dirfd is not None else {}
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    if create:
        flags |= os.O_CREAT
    try:
        fd = os.open(target, flags, 0o600, **kwargs)
    except FileNotFoundError:
        if create:
            raise
        return
    try:
        _check_private_file(fd)
        if not create:
            os.unlink(target, **kwargs)
    finally:
        os.close(fd)


def _marker_exists(directory):
    path, dirfd, _ = directory
    name = 'worker.stop'
    try:
        os.stat(name if dirfd is not None else path / name,
                follow_symlinks=False, **({'dir_fd': dirfd} if dirfd is not None else {}))
        return True
    except FileNotFoundError:
        return False


def _open_ledger(directory):
    path, dirfd, _ = directory
    name = 'worker.sqlite3'
    fd = os.open(name if dirfd is not None else path / name,
                 os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600,
                 **({'dir_fd': dirfd} if dirfd is not None else {}))
    try:
        _check_private_file(fd)
    finally:
        os.close(fd)
    return sqlite3.connect(str(path / name), timeout=5)


def _station_defaults(nas_config, hostname, facility):
    return nas_config.defaults(hostname, facility)


def _advance_legacy(page, limit=8, clock=time.monotonic):
    deadline = clock() + 1.0
    for _ in range(limit):
        if page():
            return True
        if clock() >= deadline:
            break
    return False


def _legacy_warning(conn):
    row = conn.execute('SELECT invalid_count FROM nas_legacy_scan_errors WHERE singleton=1').fetchone()
    return bool(row and row[0])


def _tick(config_path, db_path, private_dir):
    import yaml
    import capi_nas_config as nas_config
    import capi_nas_discovery as discovery
    import capi_nas_state as state
    from capi_nas_smb import SMBClient

    uri = Path(db_path).resolve().as_uri()
    # Open only an existing DB; the main service owns its initialization.
    with closing(sqlite3.connect(uri + '?mode=ro', uri=True, timeout=5)) as check:
        if not _tracking_ok(check):
            print('TRACKING_FAILED')
            return 1
    with Path(config_path).open('r', encoding='utf-8') as stream:
        service = yaml.safe_load(stream)
    heatmap_root = (service.get('heatmap') or {}).get('base_dir', '/data/capi_ai/heatmaps')
    facility = (service.get('mes_report') or {}).get('facility', '')
    defaults = _station_defaults(nas_config, socket.gethostname(), facility)
    with nas_config._private_directory(private_dir) as directory:
        lock = _WorkerLock(directory)
        try:
            if not lock.acquire():
                return 0
            if _marker_exists(directory):
                return 0
            with closing(sqlite3.connect(uri + '?mode=rw', uri=True, timeout=5)) as main_db:
                if not _tracking_ok(main_db):
                    return 1
                with closing(_open_ledger(directory)) as ledger:
                    @contextmanager
                    def reader():
                        with closing(sqlite3.connect(uri + '?mode=ro', uri=True, timeout=5)) as conn:
                            yield conn

                    def load_config():
                        return nas_config.read_config(private_dir, main_db, defaults=defaults)

                    settings = load_config()
                    history_error = False
                    history_warning = False
                    if settings.get('history'):
                        def index_page():
                            with closing(sqlite3.connect(uri + '?mode=rw', uri=True, timeout=5)) as index:
                                return discovery.advance_legacy_index(index, heatmap_root=heatmap_root)
                        try:
                            _advance_legacy(index_page)
                            with reader() as conn:
                                history_warning = _legacy_warning(conn)
                        except Exception:
                            history_error = True
                            print('UPLOAD_FAILED')
                    ledger.execute('''CREATE TABLE IF NOT EXISTS nas_control_errors (
                        singleton INTEGER PRIMARY KEY CHECK(singleton=1), code TEXT NOT NULL)''')
                    if history_error or history_warning:
                        ledger.execute('INSERT OR REPLACE INTO nas_control_errors VALUES(1,?)', ('UPLOAD_FAILED',))
                    else:
                        ledger.execute('DELETE FROM nas_control_errors WHERE singleton=1')
                    ledger.commit()

                    def history_allowed():
                        if history_error:
                            return False
                        try:
                            with reader() as conn:
                                return bool(nas_config.read_config(private_dir, conn, defaults=defaults)['history'])
                        except Exception:
                            return False

                    def discover(conn, settings):
                        enabled = {k for k, v in settings.get('enabled_types', {}).items() if v}
                        return discovery.discover(conn, heatmap_root=heatmap_root,
                                                  history=bool(settings.get('history')) and not history_error,
                                                  enabled=enabled)

                    def permit(conn, item):
                        if item.event_id is None:
                            value = discovery.legacy_permit(conn, item)
                        else:
                            value = state.snapshot_permit(conn, item.event_id, str(item.source_path))
                        return (item, value) if value is not None else None

                    def revalidate(conn, value):
                        item, saved = value
                        if item.event_id is None:
                            return discovery.legacy_still_valid(conn, item, saved)
                        return state.snapshot_still_valid(conn, saved)

                    deps = {'reader': reader, 'discover': discover, 'allocate_target': discovery.allocate_target,
                             'permit': permit, 'revalidate': revalidate,
                             'snapshot': lambda item: snapshot_file(private_dir, item, heatmap_root=heatmap_root),
                             'history_allowed': history_allowed,
                             'recover': lambda: _recover_tracking(main_db, db_path, state)}
                    def smb_factory(settings):
                        return SMBClient(dict(settings, private_dir=str(private_dir)))
                    now = datetime.now()
                    outcome = _process_tick(main_db, ledger, load_config, smb_factory, deps,
                                            now, lambda: _marker_exists(directory))
                    errors = ['UPLOAD_FAILED'] if history_error or history_warning else []
                    try:
                        row = ledger.execute('SELECT last_errors FROM nas_worker_runs WHERE singleton=1').fetchone()
                        if row:
                            saved = json.loads(row[0])
                            if isinstance(saved, list):
                                errors.extend(saved)
                    except (sqlite3.Error, ValueError, TypeError):
                        pass
                    if outcome:
                        errors.append('UPLOAD_FAILED')
                    _log_tick(directory, now, errors)
                    return outcome
        finally:
            lock.close()


def _paths(config_path):
    import yaml
    path = Path(config_path)
    if not path.is_absolute():
        raise ValueError('Absolute configuration path required')
    with path.open('r', encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    db_path = Path((config.get('database') or {}).get('path', '/data/capi_ai/capi_results.db')).expanduser()
    if not db_path.is_absolute():
        # The service resolves relative paths against its working directory.
        db_path = Path.cwd() / db_path
    return db_path, db_path.parent / '.capi-nas-state'


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('tick', 'quiesce', 'resume'):
        command = sub.add_parser(name)
        command.add_argument('--config', required=True)
        if name == 'quiesce':
            command.add_argument('--timeout', type=float, required=True)
    args = parser.parse_args(argv)
    try:
        db_path, private_dir = _paths(args.config)
        if args.command == 'tick':
            return _tick(args.config, db_path, private_dir)
        if args.command == 'resume':
            try:
                private_dir.lstat()
            except FileNotFoundError:
                return 0
        from capi_nas_config import _private_directory
        with _private_directory(private_dir) as directory:
            if args.command == 'resume':
                _marker(directory, False)
                return 0
            lock = _WorkerLock(directory)
            try:
                return quiesce(lambda: _marker(directory, True), lock, args.timeout)
            finally:
                lock.close()
    except Exception:
        print('NAS worker control unavailable')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
