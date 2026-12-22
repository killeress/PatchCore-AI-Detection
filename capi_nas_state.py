"""Transactional NAS tracking metadata."""

from contextlib import contextmanager
from dataclasses import dataclass
import errno
import json
import logging
import os
from pathlib import Path
import stat
import threading
from urllib.parse import unquote, urlsplit
import uuid


_write_context = threading.local()
_logger = logging.getLogger(__name__)
_process_owners = {}
_process_owners_lock = threading.Lock()


def _reset_owners_after_fork():
    global _process_owners, _process_owners_lock
    for guard in _process_owners.values():
        try:
            guard.close()
        except OSError:
            pass
    _process_owners = {}
    _process_owners_lock = threading.Lock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_reset_owners_after_fork)


class _OwnerLockHandle:
    def __init__(self, fd, path, token):
        self.fd = None
        info = os.fstat(fd)
        if not info.st_ino:
            raise OSError('NAS owner lock identity unavailable')
        self.identity = (str(info.st_dev), str(info.st_ino))
        self.path = path
        self.token = token
        self.fd = fd

    def remove_owned(self):
        if self.fd is None or self.path.name != self.token:
            raise OSError('NAS owner lock is not held')
        from capi_nas_config import _private_directory
        with _private_directory(self.path.parent.parent):
            with _private_directory(self.path.parent) as (_, dirfd, _):
                kwargs = {'dir_fd': dirfd} if dirfd is not None else {}
                target = self.token if dirfd is not None else self.path
                opened = os.fstat(self.fd)
                current = os.stat(target, follow_symlinks=False, **kwargs)
                if (not stat.S_ISREG(current.st_mode) or current.st_nlink != 1 or
                        (str(opened.st_dev), str(opened.st_ino)) != self.identity or
                        (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
                    raise OSError('NAS owner lock identity changed before cleanup')
                os.unlink(target, **kwargs)

    def close(self):
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)

    def __del__(self):
        self.close()


class OwnerLocks:
    """One OS lock per process and database, held until process exit."""
    def __init__(self, db_path):
        self.db_path = os.path.normcase(str(Path(db_path).resolve()))
        self.directory = Path(self.db_path).parent / '.capi-nas-state' / 'owners'

    def owner(self):
        with _process_owners_lock:
            guard = _process_owners.get(self.db_path)
            if guard is None:
                guard = self.create(uuid.uuid4().hex)
                _process_owners[self.db_path] = guard
            return guard

    @staticmethod
    def _lock(fd):
        if os.name == 'nt':
            import msvcrt
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def create(self, token):
        if len(token) != 32 or any(ch not in '0123456789abcdef' for ch in token):
            raise ValueError('Invalid NAS owner token')
        from capi_nas_config import _private_directory
        flags = (os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0) |
                 getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0))
        with _private_directory(self.directory.parent):
            with _private_directory(self.directory) as (_, dirfd, _):
                kwargs = {'dir_fd': dirfd} if dirfd is not None else {}
                target = token if dirfd is not None else self.directory / token
                fd = os.open(target, flags, 0o600, **kwargs)
                try:
                    os.set_inheritable(fd, False)
                    os.write(fd, b'1')
                    self._lock(fd)
                    return _OwnerLockHandle(fd, self.directory / token, token)
                except BaseException:
                    try:
                        opened = os.fstat(fd)
                        current = os.stat(target, follow_symlinks=False, **kwargs)
                        if (not opened.st_ino or not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or
                                not stat.S_ISREG(current.st_mode) or current.st_nlink != 1 or
                                getattr(current, 'st_file_attributes', 0) & 0x400 or
                                (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
                            raise OSError('NAS owner lock identity changed before cleanup')
                        os.unlink(target, **kwargs)
                    except Exception:
                        _logger.exception('Unable to safely remove failed NAS owner lock')
                    try:
                        os.close(fd)
                    except Exception:
                        _logger.exception('Unable to close failed NAS owner lock')
                    raise

    def acquire_existing(self, token, identity):
        # A missing or inaccessible file cannot prove that its owner is dead.
        if len(token) != 32 or any(ch not in '0123456789abcdef' for ch in token):
            raise ValueError('Invalid NAS owner token')
        from capi_nas_config import _private_directory
        path = self.directory / token
        with _private_directory(self.directory.parent):
            with _private_directory(self.directory) as (_, dirfd, _):
                kwargs = {'dir_fd': dirfd} if dirfd is not None else {}
                target = token if dirfd is not None else path
                fd = None
                try:
                    fd = os.open(target, os.O_RDWR | getattr(os, 'O_BINARY', 0) |
                                 getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0), **kwargs)
                    os.set_inheritable(fd, False)
                    opened = os.fstat(fd)
                    current = os.stat(target, follow_symlinks=False, **kwargs)
                    if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or
                            (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino) or
                            (str(opened.st_dev), str(opened.st_ino)) != tuple(identity)):
                        raise OSError('NAS owner lock identity is not stable')
                    try:
                        self._lock(fd)
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN):
                            raise
                        os.close(fd)
                        return None
                    current = os.stat(target, follow_symlinks=False, **kwargs)
                    if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
                        raise OSError('NAS owner lock identity changed')
                    return _OwnerLockHandle(fd, path, token)
                except OSError:
                    if fd is not None:
                        os.close(fd)
                    raise


class WriteIntents(list):
    failed = False


@contextmanager
def capture_write_intents():
    """Collect writes only within this thread's explicitly activated scope."""
    previous = getattr(_write_context, "current", None)
    intents = WriteIntents()
    _write_context.current = intents
    try:
        yield intents
    finally:
        _write_context.current = previous


@contextmanager
def file_write_intent(path):
    """Track an attempted write without changing its return or exceptions."""
    entry = None
    intents = None
    try:
        intents = getattr(_write_context, "current", None)
        if intents is not None:
            entry = {"path": str(Path(path).resolve()), "succeeded": False}
            intents.append(entry)
    except Exception:
        if intents is not None:
            intents.failed = True
        _logger.exception("Unable to record NAS write intent")
    if intents is not None and getattr(intents, "untracked_db", None) is not None:
        try:
            intents.untracked_db._mark_nas_tracking_failed()
        except Exception:
            _logger.exception("Unable to persist unscoped NAS write failure")
    yield entry


@contextmanager
def producer_capture(db, scope, *, heatmap_root=None, timeout=None):
    """Hold no database/network lock while a producer creates its files."""
    operation = None
    try:
        if db is not None and scope:
            if timeout is not None:
                try:
                    operation = db.begin_nas_scope(scope, heatmap_root=heatmap_root, timeout=timeout)
                except TypeError:
                    operation = db.begin_nas_scope(scope, heatmap_root=heatmap_root)
            else:
                operation = db.begin_nas_scope(scope, heatmap_root=heatmap_root)
    except Exception:
        _logger.exception("Unable to start NAS producer tracking")
        try:
            db._mark_nas_tracking_failed()
        except Exception:
            _logger.exception("Unable to persist NAS tracking failure")
    if not operation:
        with capture_write_intents() as intents:
            intents.untracked_db = db
            yield None
        return
    try:
        with capture_write_intents() as intents:
            operation["intents"] = intents
            yield operation
    except BaseException:
        try:
            db.abort_nas_scope(operation)
        except Exception:
            _logger.exception("Unable to abort NAS producer tracking")
        raise


def initialize(conn):
    """Initialize metadata in the caller's transaction, without committing it."""
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_metadata (
        singleton INTEGER PRIMARY KEY CHECK(singleton=1),
        baseline_record_id INTEGER NOT NULL,
        tracking_failed INTEGER NOT NULL DEFAULT 0
    )""")
    # A new installation starts tracking before any producer writes. Never
    # clear a failure that a previous process already recorded.
    conn.execute("""INSERT OR IGNORE INTO nas_metadata(singleton, baseline_record_id, tracking_failed)
        SELECT 1, COALESCE(MAX(id), 0), 0 FROM inference_records""")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_config_head (
        singleton INTEGER PRIMARY KEY CHECK(singleton=1),
        active_generation TEXT NULL, updated_at TEXT NOT NULL DEFAULT ''
    )""")
    conn.execute("INSERT OR IGNORE INTO nas_config_head(singleton) VALUES (1)")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_category_epochs (
        kind TEXT PRIMARY KEY, enabled INTEGER NOT NULL,
        enabled_from_event_id INTEGER NOT NULL DEFAULT 0
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_record_generation (
        record_id INTEGER PRIMARY KEY, generation INTEGER NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, record_id INTEGER NOT NULL,
        generation INTEGER NOT NULL, kind TEXT NOT NULL, source_id INTEGER NOT NULL,
        observed_at TEXT NOT NULL DEFAULT (datetime('now')),
        source_snapshot TEXT NOT NULL DEFAULT ''
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_scopes (
        scope TEXT PRIMARY KEY, epoch INTEGER NOT NULL DEFAULT 0,
        dirty INTEGER NOT NULL DEFAULT 0
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_scope_operations (
        op_id TEXT PRIMARY KEY, scope TEXT NOT NULL, start_epoch INTEGER NOT NULL,
        finish_epoch INTEGER, start_tick INTEGER NOT NULL, finish_tick INTEGER,
        active INTEGER NOT NULL DEFAULT 1
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_path_owner (
        path_key TEXT PRIMARY KEY, scope TEXT NOT NULL, op_id TEXT NOT NULL,
        record_id INTEGER NOT NULL, generation INTEGER NOT NULL,
        uncertain INTEGER NOT NULL DEFAULT 0
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_event_paths (
        event_id INTEGER NOT NULL, path_key TEXT NOT NULL, op_id TEXT NOT NULL,
        PRIMARY KEY(event_id, path_key)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_operation_writes (
        op_id TEXT NOT NULL, path_key TEXT NOT NULL, succeeded INTEGER NOT NULL,
        PRIMARY KEY(op_id,path_key)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_scope_owners (
        op_id TEXT PRIMARY KEY, owner_token TEXT, file_device TEXT, file_inode TEXT
    )""")
    owner_columns = {row[1] for row in conn.execute('PRAGMA table_info(nas_scope_owners)')}
    for column in ('owner_token', 'file_device', 'file_inode'):
        if column not in owner_columns:
            conn.execute(f'ALTER TABLE nas_scope_owners ADD COLUMN {column} TEXT')
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_recovered_scopes (
        scope TEXT PRIMARY KEY, finish_tick INTEGER NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_owner_anomalies (
        op_id TEXT PRIMARY KEY
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS nas_owner_cleanup_errors (
        op_id TEXT PRIMARY KEY
    )""")
    # Archive lookups should not scan all previous writes or scope operations.
    conn.execute("CREATE INDEX IF NOT EXISTS idx_nas_operation_path ON nas_operation_writes(path_key)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_nas_active_scope ON nas_scope_operations(scope) WHERE active=1")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_nas_dirty_scope ON nas_scopes(scope) WHERE dirty=1")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_nas_scope_clock ON nas_scope_operations(start_tick)")


def begin_scope(conn, scope, op_id, *, owner_token=None, owner_identity=None):
    if not scope or not op_id:
        raise ValueError("NAS scope and operation ID are required")
    scope = str(Path(scope).resolve())
    if not conn.in_transaction:
        conn.execute("BEGIN")
    conn.execute("SAVEPOINT nas_begin_scope")
    try:
        conn.execute("INSERT OR IGNORE INTO nas_scopes(scope) VALUES (?)", (scope,))
        conn.execute("UPDATE nas_scopes SET epoch=epoch+1 WHERE scope=?", (scope,))
        epoch = conn.execute("SELECT epoch FROM nas_scopes WHERE scope=?", (scope,)).fetchone()[0]
        tick = conn.execute("SELECT COALESCE(MAX(start_tick),0)+1 FROM nas_scope_operations").fetchone()[0]
        conn.execute("INSERT INTO nas_scope_operations(op_id,scope,start_epoch,start_tick) VALUES (?,?,?,?)",
                     (op_id, scope, epoch, tick))
        if owner_identity is not None:
            conn.execute("INSERT INTO nas_scope_owners(op_id,owner_token,file_device,file_inode) VALUES (?,?,?,?)",
                         (op_id, owner_token, *owner_identity))
    except Exception:
        conn.execute("ROLLBACK TO SAVEPOINT nas_begin_scope")
        raise
    finally:
        conn.execute("RELEASE SAVEPOINT nas_begin_scope")
    return epoch


def recover_abandoned(conn, owner_locks):
    """Caller holds BEGIN IMMEDIATE and keeps returned guards until transaction end."""
    if not conn.in_transaction:
        raise RuntimeError('NAS recovery requires a write transaction')
    guards = []
    try:
        groups = {}
        for op_id, scope, token, device, inode in conn.execute("""SELECT o.op_id,o.scope,own.owner_token,own.file_device,own.file_inode FROM nas_scope_operations o
                JOIN nas_scope_owners own ON own.op_id=o.op_id WHERE o.active=1""").fetchall():
            groups.setdefault((token, device, inode), []).append((op_id, scope))
        for (token, device, inode), operations in groups.items():
            try:
                if not token or not device or not inode:
                    raise ValueError('NAS owner identity is missing')
                guard = owner_locks.acquire_existing(token, (device, inode))
            except (OSError, ValueError):
                conn.executemany('INSERT OR IGNORE INTO nas_owner_anomalies(op_id) VALUES (?)',
                                 ((op_id,) for op_id, _ in operations))
                continue
            if guard is not None:
                # Track the acquired lock before the next database operation so
                # a rollback path always releases it, even if that SQL fails.
                guards.append(guard)
            conn.executemany('DELETE FROM nas_owner_anomalies WHERE op_id=?',
                             ((op_id,) for op_id, _ in operations))
            if guard is None:
                continue
            for op_id, scope in operations:
                tick = conn.execute('SELECT COALESCE(MAX(start_tick),0) FROM nas_scope_operations').fetchone()[0]
                conn.execute("""INSERT INTO nas_recovered_scopes(scope,finish_tick) VALUES (?,?)
                    ON CONFLICT(scope) DO UPDATE SET finish_tick=MAX(finish_tick,excluded.finish_tick)""", (scope, tick))
                result = conn.execute("""UPDATE nas_scope_operations SET active=0,
                    finish_epoch=(SELECT epoch FROM nas_scopes WHERE scope=?), finish_tick=?
                    WHERE op_id=? AND scope=? AND active=1""", (scope, tick, op_id, scope))
                if result.rowcount != 1:
                    raise ValueError('Unknown or inactive NAS operation')
        return guards
    except BaseException:
        for guard in guards:
            try:
                guard.close()
            except Exception:
                _logger.warning('Unable to release NAS recovery lock')
        raise


def release_owner_guards(conn, guards, *, committed):
    """Release guards after commit/rollback; never delete an active operation's file."""
    errors = []
    for guard in guards:
        try:
            if committed:
                row = conn.execute('''SELECT 1 FROM nas_scope_operations o JOIN nas_scope_owners own
                    ON own.op_id=o.op_id WHERE own.owner_token=? AND o.active=1 LIMIT 1''',
                                   (guard.token,)).fetchone()
                if row is None:
                    guard.remove_owned()
        except Exception:
            errors.append(guard.token)
            _logger.exception('Unable to safely remove NAS owner lock')
        finally:
            try:
                guard.close()
            except Exception:
                errors.append(guard.token)
                _logger.exception('Unable to release NAS owner lock')
    if errors:
        try:
            conn.executemany('INSERT OR IGNORE INTO nas_owner_cleanup_errors(op_id) VALUES (?)',
                             ((token,) for token in errors))
            conn.commit()
        except Exception:
            conn.rollback()
            _logger.exception('Unable to persist NAS owner cleanup error')


def finish_scope(conn, scope, op_id):
    scope = str(Path(scope).resolve())
    if conn.execute("SELECT 1 FROM nas_scope_operations WHERE op_id=? AND scope=? AND active=1",
                    (op_id, scope)).fetchone() is None:
        raise ValueError("Unknown or inactive NAS operation")
    conn.execute("""UPDATE nas_path_owner SET uncertain=1 WHERE path_key IN (
        SELECT w.path_key FROM nas_operation_writes w WHERE w.op_id=? AND
        (w.succeeded=0 OR NOT EXISTS (SELECT 1 FROM nas_event_paths e
         WHERE e.op_id=w.op_id AND e.path_key=w.path_key)))""", (op_id,))
    cursor = conn.execute("""UPDATE nas_scope_operations SET active=0,
        finish_epoch=(SELECT epoch FROM nas_scopes WHERE scope=?),
        finish_tick=(SELECT COALESCE(MAX(start_tick),0) FROM nas_scope_operations)
        WHERE op_id=? AND scope=? AND active=1""", (scope, op_id, scope))
    if cursor.rowcount != 1:
        raise ValueError("Unknown or inactive NAS operation")


def abort_scope(conn, scope, op_id):
    scope = str(Path(scope).resolve())
    finish_scope(conn, scope, op_id)
    conn.execute("UPDATE nas_scopes SET dirty=1 WHERE scope=?", (scope,))


def _path_key(path):
    return os.path.normcase(str(Path(path).resolve()))


def record_write_intents(conn, scope, op_id, intents):
    scope = str(Path(scope).resolve())
    if conn.execute("SELECT 1 FROM nas_scope_operations WHERE op_id=? AND scope=? AND active=1",
                    (op_id, scope)).fetchone() is None:
        raise ValueError("NAS producer operation is not active")
    for intent in intents:
        path_key = _path_key(intent["path"])
        if not Path(path_key).is_relative_to(Path(_path_key(scope))):
            raise ValueError("NAS write is outside its producer scope")
        conn.execute("""INSERT INTO nas_operation_writes(op_id,path_key,succeeded) VALUES (?,?,?)
            ON CONFLICT(op_id,path_key) DO UPDATE SET succeeded=MIN(succeeded,excluded.succeeded)""",
            (op_id, path_key, int(bool(intent["succeeded"]))))


@dataclass(frozen=True)
class SnapshotPermit:
    event_id: int
    source_path: str
    scope: str
    epoch: int
    op_id: str
    ancestor_scopes: tuple = ()


def _event_paths(event, heatmap_root):
    references = []
    if event[2] in ("overview", "tile", "edge"):
        references = [event[3]] if event[3] else []
    elif event[2] == "side":
        payload = json.loads(event[3])
        def strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for child in value.values():
                    yield from strings(child)
            elif isinstance(value, list):
                for child in value:
                    yield from strings(child)
        references = list(strings(payload.get("artifacts", {}))) if isinstance(payload, dict) else []
    elif event[2] == "within" and heatmap_root:
        detail = json.loads(event[3])
        root = Path(heatmap_root).resolve()
        for visual in detail.get("visuals", []) if isinstance(detail, dict) else []:
            urls = visual.get("urls", {}) if isinstance(visual, dict) else {}
            for url in urls.values() if isinstance(urls, dict) else []:
                if not isinstance(url, str):
                    continue
                parsed = urlsplit(url)
                decoded = unquote(parsed.path)
                if (parsed.scheme or parsed.netloc or parsed.query or parsed.fragment or
                        not decoded.startswith("/heatmaps/") or "\\" in decoded or
                        "\x00" in decoded or "%" in decoded):
                    continue
                parts = decoded[len("/heatmaps/"):].split("/")
                if any(part in ("", ".", "..") for part in parts):
                    continue
                candidate = root.joinpath(*parts).resolve()
                if candidate.is_relative_to(root):
                    references.append(str(candidate))
    return {_path_key(value) for value in references if value}


def _link_artifact(conn, event_id, event, scope, op_id, start_tick, path_key):
    previous = conn.execute("""SELECT p.record_id,p.op_id,p.uncertain,o.finish_tick
        FROM nas_path_owner p LEFT JOIN nas_scope_operations o ON o.op_id=p.op_id
        WHERE p.path_key=?""", (path_key,)).fetchone()
    uncertain = bool(previous and (previous[2] or previous[0] != event[0] or
        (previous[1] != op_id and (previous[3] is None or previous[3] >= start_tick))))
    if not uncertain:
        uncertain = any(start_tick <= tick and Path(path_key).is_relative_to(Path(_path_key(recovered)))
                        for recovered, tick in conn.execute('SELECT scope,finish_tick FROM nas_recovered_scopes'))
    conn.execute("""INSERT INTO nas_path_owner(path_key,scope,op_id,record_id,generation,uncertain)
        VALUES (?,?,?,?,?,?) ON CONFLICT(path_key) DO UPDATE SET
        scope=excluded.scope,op_id=excluded.op_id,record_id=excluded.record_id,
        generation=excluded.generation,uncertain=excluded.uncertain""",
        (path_key, scope, op_id, event[0], event[1], int(uncertain)))
    conn.execute("INSERT INTO nas_event_paths(event_id,path_key,op_id) VALUES (?,?,?)",
                 (event_id, path_key, op_id))


def record_artifact(conn, event_id, scope, op_id, source_path, *, heatmap_root=None):
    scope = str(Path(scope).resolve())
    path_key = _path_key(source_path)
    if not Path(path_key).is_relative_to(Path(_path_key(scope))):
        raise ValueError("NAS source is outside its producer scope")
    event = conn.execute("SELECT record_id,generation,kind,source_snapshot FROM nas_events WHERE id=?",
                         (event_id,)).fetchone()
    operation = conn.execute("SELECT start_tick FROM nas_scope_operations WHERE op_id=? AND scope=? AND active=1",
                             (op_id, scope)).fetchone()
    if not event or not operation:
        raise ValueError("NAS event or active producer is missing")
    if path_key not in _event_paths(event, heatmap_root):
        raise ValueError("NAS event does not reference this source path")
    _link_artifact(conn, event_id, event, scope, op_id, operation[0], path_key)


def finish_producer(conn, scope, op_id, intents, event_ids, *, heatmap_root=None):
    """Record actual writes, link referenced paths and finish in the caller's transaction."""
    if getattr(intents, "failed", False):
        abort_scope(conn, scope, op_id)
        return
    scope = str(Path(scope).resolve())
    record_write_intents(conn, scope, op_id, intents)
    start_tick = conn.execute("SELECT start_tick FROM nas_scope_operations WHERE op_id=? AND scope=? AND active=1",
                              (op_id, scope)).fetchone()[0]
    written = {row[0] for row in conn.execute(
        "SELECT path_key FROM nas_operation_writes WHERE op_id=? AND succeeded=1", (op_id,))}
    for event_id in dict.fromkeys(event_ids):
        event = conn.execute("SELECT record_id,generation,kind,source_snapshot FROM nas_events WHERE id=?",
                             (event_id,)).fetchone()
        if event is None:
            continue
        try:
            paths = _event_paths(event, heatmap_root)
        except ValueError:
            continue
        for path_key in paths & written:
            _link_artifact(conn, event_id, event, scope, op_id, start_tick, path_key)
    finish_scope(conn, scope, op_id)


def snapshot_permit(conn, event_id, source_path):
    # A caller-held read transaction may be an old WAL snapshot.  Never issue a
    # permit from it; callers must use a fresh, short-lived read connection.
    if conn.in_transaction:
        return None
    path_key = _path_key(source_path)
    rows = conn.execute("""SELECT p.scope,s.epoch,p.op_id,
        anc.scope,anc.epoch,anc.dirty,anc.active,anc.recovered
        FROM nas_event_paths e
        JOIN nas_path_owner p ON p.path_key=e.path_key AND p.op_id=e.op_id
        JOIN nas_events event ON event.id=e.event_id AND event.record_id=p.record_id
             AND event.generation=p.generation
        JOIN nas_scope_operations owner ON owner.op_id=p.op_id
        JOIN nas_scopes s ON s.scope=p.scope
        LEFT JOIN (
            SELECT sc.scope AS scope, sc.epoch AS epoch, sc.dirty AS dirty,
                   EXISTS(SELECT 1 FROM nas_scope_operations o WHERE o.scope=sc.scope AND o.active=1) AS active,
                   0 AS recovered, NULL AS finish_tick
            FROM nas_scopes sc
            UNION ALL
            SELECT o.scope, NULL, 0, 1, 0, NULL
            FROM nas_scope_operations o WHERE o.active=1
            UNION ALL
            SELECT r.scope, NULL, 0, 0, 1, r.finish_tick
            FROM nas_recovered_scopes r
        ) anc ON anc.finish_tick IS NULL OR anc.finish_tick>=owner.start_tick
        WHERE e.event_id=? AND e.path_key=? AND p.uncertain=0 AND s.dirty=0
        AND EXISTS (SELECT 1 FROM nas_metadata WHERE singleton=1 AND tracking_failed=0)
        AND NOT EXISTS (SELECT 1 FROM nas_scope_operations o WHERE o.scope=p.scope AND o.active=1)""",
        (event_id, path_key)).fetchall()
    if not rows:
        return None
    target = Path(path_key)
    ancestors = set()
    for _, _, _, anc_scope, anc_epoch, anc_dirty, anc_active, anc_recovered in rows:
        if anc_scope is None:
            continue
        anc_key = _path_key(anc_scope)
        if target.is_relative_to(Path(anc_key)):
            if anc_dirty or anc_active or anc_recovered:
                return None
            if anc_epoch is not None:
                ancestors.add((anc_key, int(anc_epoch)))
    scope, epoch, op_id = rows[0][0], rows[0][1], rows[0][2]
    return SnapshotPermit(event_id, path_key, scope, epoch, op_id, tuple(sorted(ancestors)))


def reset_tracking_failure(conn):
    """Safely clear tracking_failed / dirty flags while advancing event boundaries.

    Pre-reset unverified events and dirty-scope files remain quarantined so only
    cleanly tracked post-reset writes can be permitted for upload.
    """
    if not conn.in_transaction:
        raise RuntimeError('NAS tracking reset requires a write transaction')
    boundary = conn.execute('SELECT COALESCE(MAX(id), 0) FROM nas_events').fetchone()[0]
    tick = conn.execute('SELECT COALESCE(MAX(start_tick), 0) FROM nas_scope_operations').fetchone()[0]
    dirty_scopes = [row[0] for row in conn.execute('SELECT scope FROM nas_scopes WHERE dirty=1').fetchall()]
    for scope in dirty_scopes:
        conn.execute("""INSERT INTO nas_recovered_scopes(scope, finish_tick) VALUES (?, ?)
            ON CONFLICT(scope) DO UPDATE SET finish_tick=MAX(finish_tick, excluded.finish_tick)""",
            (scope, tick))
    conn.execute('UPDATE nas_scopes SET dirty=0 WHERE dirty=1')
    conn.execute("""UPDATE nas_category_epochs
        SET enabled_from_event_id=MAX(enabled_from_event_id, ?)
        WHERE enabled=1""", (boundary,))
    conn.execute('UPDATE nas_metadata SET tracking_failed=0 WHERE singleton=1')
    conn.execute('DELETE FROM nas_owner_cleanup_errors')
    conn.execute("""DELETE FROM nas_owner_anomalies WHERE op_id NOT IN (
        SELECT op_id FROM nas_scope_operations WHERE active=1)""")
    return {'boundary_event_id': int(boundary), 'cleared_dirty_scopes': len(dirty_scopes)}


def recovered_path(conn, event_id, source_path):
    """Whether the current event owner predates a recovery affecting its path."""
    path_key = _path_key(source_path)
    scopes = conn.execute("""SELECT recovered.scope FROM nas_event_paths e
        JOIN nas_path_owner p ON p.path_key=e.path_key AND p.op_id=e.op_id
        JOIN nas_events event ON event.id=e.event_id AND event.record_id=p.record_id
             AND event.generation=p.generation
        JOIN nas_scope_operations owner ON owner.op_id=p.op_id
        JOIN nas_recovered_scopes recovered ON recovered.finish_tick>=owner.start_tick
        WHERE e.event_id=? AND e.path_key=?""", (event_id, path_key)).fetchall()
    return any(Path(path_key).is_relative_to(Path(_path_key(scope))) for scope, in scopes)


def snapshot_still_valid(conn, permit):
    return isinstance(permit, SnapshotPermit) and snapshot_permit(conn, permit.event_id, permit.source_path) == permit


def generation(conn, record_id):
    row = conn.execute("SELECT generation FROM nas_record_generation WHERE record_id=?",
                       (record_id,)).fetchone()
    return int(row[0]) if row else 0


def bump_rerun(conn, record_id):
    conn.execute("""INSERT INTO nas_record_generation(record_id, generation) VALUES (?, 1)
        ON CONFLICT(record_id) DO UPDATE SET generation=generation+1""", (record_id,))
    return generation(conn, record_id)


def record_event(conn, record_id, generation, kind, source_id):
    queries = {
        "overview": "SELECT heatmap_path FROM image_results WHERE id=? AND record_id=?",
        "tile": "SELECT c.heatmap_path FROM tile_results c JOIN image_results i ON i.id=c.image_result_id WHERE c.id=? AND i.record_id=?",
        "edge": "SELECT c.heatmap_path FROM edge_defect_results c JOIN image_results i ON i.id=c.image_result_id WHERE c.id=? AND i.record_id=?",
        "side": "SELECT payload FROM side_white_results WHERE id=? AND record_id=?",
        "within": "SELECT detail_json FROM within_spec_review_log WHERE id=? AND inference_record_id=? AND source='inference'",
    }
    if kind not in queries:
        raise ValueError("Invalid NAS event kind")
    row = conn.execute(queries[kind], (source_id, record_id)).fetchone()
    if row is None:
        raise ValueError("NAS event source is missing or belongs to another record")
    snapshot = row[0] if row[0] is not None else ""
    cursor = conn.execute("""INSERT INTO nas_events
        (record_id, generation, kind, source_id, source_snapshot) VALUES (?, ?, ?, ?, ?)""",
        (record_id, generation, kind, source_id, snapshot))
    return cursor.lastrowid
