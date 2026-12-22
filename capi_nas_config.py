"""Private NAS configuration, activated together with event boundaries."""

import copy
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import stat
import uuid
from contextlib import contextmanager


_KINDS = ('overview', 'tile', 'side', 'within', 'edge')
_JUDGMENT_FILTERS = ('all', 'ng_only', 'custom')
_JUDGMENT_VALUES = ('NG', 'OK', 'OK-i', 'OK-s', 'ERR')
_DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
_KEYS = {'enabled', 'server', 'share', 'base_path', 'domain', 'username', 'password',
         'interval_minutes', 'enabled_types', 'history',
         'judgment_filter', 'judgment_values', 'backfill_start_date', 'backfill_end_date'}
_CORE_KEYS = {'server', 'share', 'base_path', 'domain', 'username', 'password',
              'interval_minutes', 'enabled_types', 'history'}
_OPTIONAL_DEFAULTS = {
    'enabled': True,
    'judgment_filter': 'all',
    'judgment_values': [],
    'backfill_start_date': '',
    'backfill_end_date': '',
}
_GENERATION = re.compile(r'^[0-9a-f]{32}$')
_PENDING = re.compile(r'^cleanup-([0-9a-f]{32})\.pending$')
_LOG = logging.getLogger(__name__)


def defaults(hostname: str, facility: str) -> dict:
    hostname = str(hostname or '').strip().casefold()
    station_capi, station_aapi = 'capi' in hostname, 'aapi' in hostname
    facility = str(facility or '').strip().upper()
    if station_capi == station_aapi or facility not in ('MOD1', 'MOD2'):
        raise ValueError('Unknown or ambiguous NAS station or facility')
    station = 'CAPI' if station_capi else 'AAPI'
    if facility == 'MOD1':
        server, share, base, domain, user = '10.172.1.110', 'hwmod1fs$', f'{station}/{station}_AI', 'nbpb', 'lcm1user'
    else:
        server, share, base, domain, user = '10.174.1.103', 'hwmod2capi$', f'ALL/AI/{station}', 'nbpd', 'lcm4adm'
    return {'enabled': True, 'server': server, 'share': share, 'base_path': base, 'domain': domain,
            'username': user, 'password': '', 'interval_minutes': 30,
            'enabled_types': {kind: kind != 'edge' for kind in _KINDS}, 'history': False,
            'judgment_filter': 'all', 'judgment_values': [],
            'backfill_start_date': '', 'backfill_end_date': ''}


def _validate_optional_date(value):
    if not isinstance(value, str):
        raise ValueError('Invalid NAS backfill date')
    if value == '':
        return ''
    if not _DATE_RE.fullmatch(value):
        raise ValueError('Invalid NAS backfill date')
    datetime.strptime(value, '%Y-%m-%d')
    return value


def _validate(config):
    if not isinstance(config, dict) or set(config) != _KEYS:
        raise ValueError('Invalid NAS configuration fields')
    for key in ('server', 'share', 'base_path', 'domain', 'username', 'password'):
        value = config[key]
        if not isinstance(value, str) or any(ord(char) < 32 or ord(char) == 127 for char in value):
            raise ValueError('Invalid NAS configuration value')
        if key != 'password' and any(char in value for char in ';"\'`|&<>'):
            raise ValueError('Invalid NAS configuration value')
    if not config['server'] or not config['share'] or not config['base_path']:
        raise ValueError('NAS server, share and base path are required')
    if any(char in config['share'] for char in '/\\') or config['share'] in ('.', '..'):
        raise ValueError('Invalid NAS share')
    if any(char in config['server'] for char in '/\\'):
        raise ValueError('Invalid NAS server')
    parts = config['base_path'].replace('\\', '/').split('/')
    if any(part in ('', '.', '..') for part in parts):
        raise ValueError('Invalid NAS base path')
    if type(config['interval_minutes']) is not int or config['interval_minutes'] <= 0:
        raise ValueError('Invalid NAS interval')
    if type(config['enabled']) is not bool:
        raise ValueError('Invalid NAS enabled option')
    if type(config['history']) is not bool:
        raise ValueError('Invalid NAS history option')
    types = config['enabled_types']
    if not isinstance(types, dict) or set(types) != set(_KINDS) or any(type(value) is not bool for value in types.values()):
        raise ValueError('Invalid NAS image types')
    j_filter = config['judgment_filter']
    if not isinstance(j_filter, str) or j_filter not in _JUDGMENT_FILTERS:
        raise ValueError('Invalid NAS judgment filter')
    j_values = config['judgment_values']
    if not isinstance(j_values, list) or any(not isinstance(item, str) or item not in _JUDGMENT_VALUES for item in j_values):
        raise ValueError('Invalid NAS judgment values')
    if j_filter == 'custom' and not j_values:
        raise ValueError('NAS custom judgment filter requires at least one judgment value')
    config['judgment_values'] = list(dict.fromkeys(j_values))
    start_date = _validate_optional_date(config['backfill_start_date'])
    end_date = _validate_optional_date(config['backfill_end_date'])
    if start_date and end_date and start_date > end_date:
        raise ValueError('Invalid NAS backfill date range')
    return config


def _migrate(config):
    if isinstance(config, dict) and _CORE_KEYS <= set(config) <= _KEYS:
        migrated = dict(config)
        for key, default_val in _OPTIONAL_DEFAULTS.items():
            if key not in migrated:
                migrated[key] = copy.deepcopy(default_val)
        config = migrated
    return _validate(config)


def public_config(config: dict) -> dict:
    result = copy.deepcopy(config)
    result['password_configured'] = bool(result.pop('password', ''))
    return result


@contextmanager
def _private_directory(path):
    path = Path(path)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise ValueError('NAS private directory must be a real directory')
    if os.name == 'posix':
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise PermissionError('NAS private directory must be owned by this user and mode 0700; contact an administrator')
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            os.close(fd)
            raise ValueError('NAS private directory changed')
        try:
            yield (path, fd, opened)
        finally:
            os.close(fd)
    else:
        yield (path, None, info)


def _version_name(generation):
    if not isinstance(generation, str) or not _GENERATION.fullmatch(generation):
        raise ValueError('Invalid NAS configuration generation')
    return f'config-{generation}.json'


def _read_version(directory, generation):
    path, dirfd, _ = directory
    name = _version_name(generation)
    before = None
    if dirfd is None:
        before = (path / name).lstat()
        if not stat.S_ISREG(before.st_mode) or getattr(before, 'st_file_attributes', 0) & 0x400:
            raise ValueError('NAS configuration file must not be a link')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(name if dirfd is not None else path / name, flags, **({'dir_fd': dirfd} if dirfd is not None else {}))
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or
                (before is not None and (before.st_dev, before.st_ino) != (info.st_dev, info.st_ino)) or
                (os.name == 'posix' and (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077))):
            raise PermissionError('Insecure NAS configuration file')
        with os.fdopen(fd, 'r', encoding='utf-8') as stream:
            fd = None
            try:
                value = json.load(stream)
            except (ValueError, UnicodeError):
                raise ValueError('Invalid NAS configuration file') from None
        return _migrate(value)
    finally:
        if fd is not None:
            os.close(fd)


def _write_version(directory, generation, value):
    path, dirfd, _ = directory
    name = _version_name(generation)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(name if dirfd is not None else path / name, flags, 0o600, **({'dir_fd': dirfd} if dirfd is not None else {}))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            fd = None
            json.dump(value, stream, ensure_ascii=True)
            stream.flush()
            os.fsync(stream.fileno())
        if dirfd is not None:
            os.fsync(dirfd)
    except BaseException:
        if fd is not None:
            os.close(fd)
            fd = None
        try:
            os.unlink(name if dirfd is not None else path / name,
                      **({'dir_fd': dirfd} if dirfd is not None else {}))
        except OSError:
            _LOG.warning('NAS incomplete version cleanup pending')
        raise
    finally:
        if fd is not None:
            os.close(fd)


def _check_directory_unchanged(directory):
    if directory is None:  # in-memory tests
        return
    path, _, opened = directory
    current = path.lstat()
    if (not stat.S_ISDIR(current.st_mode) or getattr(current, 'st_file_attributes', 0) & 0x400 or
            (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino) or
            (os.name == 'posix' and (current.st_uid != os.geteuid() or stat.S_IMODE(current.st_mode) & 0o077))):
        raise ValueError('NAS private directory changed')


def _queue_cleanup(directory, generation):
    if directory is None or generation is None:
        return
    path, dirfd, _ = directory
    _version_name(generation)
    name = f'cleanup-{generation}.pending'
    try:
        fd = os.open(name if dirfd is not None else path / name,
                     os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0),
                     0o600, **({'dir_fd': dirfd} if dirfd is not None else {}))
    except FileExistsError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if dirfd is not None:
        os.fsync(dirfd)


def _drain_cleanup(directory, conn):
    if directory is None:
        return
    path, dirfd, _ = directory
    try:
        _check_directory_unchanged(directory)
        names = os.listdir(dirfd if dirfd is not None else path)
        for marker in names:
            match = _PENDING.fullmatch(marker)
            if not match or match[1] == _active(conn):
                continue
            generation = match[1]
            name = _version_name(generation)
            try:
                # Only a validated, owned version named by our pending marker is removed.
                _read_version(directory, generation)
                os.unlink(name if dirfd is not None else path / name,
                          **({'dir_fd': dirfd} if dirfd is not None else {}))
            except FileNotFoundError:
                pass
            os.unlink(marker if dirfd is not None else path / marker,
                      **({'dir_fd': dirfd} if dirfd is not None else {}))
        if dirfd is not None:
            os.fsync(dirfd)
    except Exception:
        # A persistent marker permits another save to retry; never log exception data.
        _LOG.warning('NAS credential version cleanup pending')


def _discard_created(directory, generation):
    if directory is None:
        return
    path, dirfd, _ = directory
    try:
        _check_directory_unchanged(directory)
        name = _version_name(generation)
        _read_version(directory, generation)
        os.unlink(name if dirfd is not None else path / name,
                  **({'dir_fd': dirfd} if dirfd is not None else {}))
    except Exception:
        try:
            _queue_cleanup(directory, generation)
        except Exception:
            pass
        _LOG.warning('NAS orphan version cleanup pending')


def _active(conn):
    row = conn.execute('SELECT active_generation FROM nas_config_head WHERE singleton=1').fetchone()
    if row is None:
        raise ValueError('NAS configuration head is not initialized')
    return row[0]


def read_config(private_dir, conn, *, defaults=None):
    generation = _active(conn)
    if generation is None:
        if defaults is None:
            raise ValueError('NAS defaults required for first use')
        save_config(private_dir, conn, {}, defaults=defaults)
        generation = _active(conn)
    with _private_directory(private_dir) as directory:
        for _ in range(5):
            try:
                return _migrate(_read_version(directory, generation))
            except FileNotFoundError:
                latest = _active(conn)
                if latest == generation or latest is None:
                    raise
                generation = latest
        raise RuntimeError('NAS configuration changed too frequently to read')


def save_config(private_dir, conn, patch, *, defaults=None):
    if not isinstance(patch, dict) or not set(patch) <= _KEYS:
        raise ValueError('Invalid NAS configuration fields')
    if conn.in_transaction:
        raise ValueError('NAS configuration requires a connection without an active transaction')
    # Register a passwordless baseline before applying the first user patch.
    # Each save uses compare-and-swap after writing outside the database lock.
    if patch and _active(conn) is None:
        save_config(private_dir, conn, {}, defaults=defaults)
    with _private_directory(private_dir) as directory:
        for _ in range(8):
            generation = _active(conn)
            if generation is None:
                if defaults is None:
                    raise ValueError('NAS defaults required for first use')
                current = copy.deepcopy(defaults)
                _validate(current)
                if current['password']:
                    raise ValueError('Initial NAS defaults must not contain a password')
            else:
                try:
                    current = _migrate(_read_version(directory, generation))
                except FileNotFoundError:
                    if _active(conn) != generation:
                        continue
                    raise
            updated = copy.deepcopy(current)
            for key, value in patch.items():
                if key == 'password' and value == '':
                    continue
                if key == 'enabled_types' and isinstance(value, dict):
                    updated[key].update(value)
                else:
                    updated[key] = value
            _validate(updated)
            new_generation = uuid.uuid4().hex
            _write_version(directory, new_generation, updated)
            try:
                _check_directory_unchanged(directory)
                _queue_cleanup(directory, generation)
                conn.execute('BEGIN IMMEDIATE')
            except BaseException:
                _discard_created(directory, new_generation)
                raise
            committing = False
            try:
                if _active(conn) != generation:
                    conn.rollback()
                    _discard_created(directory, new_generation)
                    continue
                boundary = conn.execute('SELECT COALESCE(MAX(id), 0) FROM nas_events').fetchone()[0]
                for kind in _KINDS:
                    row = conn.execute('SELECT enabled, enabled_from_event_id FROM nas_category_epochs WHERE kind=?', (kind,)).fetchone()
                    enabled = updated['enabled_types'][kind]
                    if row is None:
                        from_event = 0 if generation is None and enabled else boundary
                    elif enabled and not row[0]:
                        from_event = boundary
                    else:
                        from_event = row[1]
                    conn.execute('INSERT INTO nas_category_epochs(kind, enabled, enabled_from_event_id) VALUES (?, ?, ?) ON CONFLICT(kind) DO UPDATE SET enabled=excluded.enabled, enabled_from_event_id=excluded.enabled_from_event_id', (kind, int(enabled), from_event))
                conn.execute("UPDATE nas_config_head SET active_generation=?, updated_at=datetime('now') WHERE singleton=1", (new_generation,))
                committing = True
                conn.commit()
            except BaseException:
                conn.rollback()
                if not committing:
                    _discard_created(directory, new_generation)
                raise
            _drain_cleanup(directory, conn)
            return public_config(updated)
    raise RuntimeError('NAS configuration changed too frequently to save')
