"""SMB image transfer. The caller must persist attempts before network I/O.

Listing before put is not atomic across SMB clients: only a single local
worker is permitted, and external writers can still race and overwrite.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile


@dataclass(frozen=True)
class UploadResult:
    remote_name: str
    bytes_uploaded: int


class SMBError(RuntimeError):
    """A bounded, non-sensitive failure category."""
    def __init__(self, category):
        self.category = category
        super().__init__('SMB ' + category)


class _PutRejected(SMBError):
    pass


# Exclude all command separators, quoting, globbing, Windows forbidden names,
# and controls rather than trying to escape ambiguous smbclient syntax.
_FORBIDDEN = re.compile(r'[\x00-\x1f\x7f"\'`;*?<>|:]')
# Real Windows/NetApp/Samba smbclient listings may omit DOS attribute letters
# when flags such as Archive (A) are cleared, so the attribute column is optional.
_ROW = re.compile(
    r'^\s{2,}(.+?)\s+(?:([ADHRSVNOTCEPIL]+)\s+)?(\d+)\s+\w{3}\s+\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\s+\d{4}\s*$'
)
_STATUS = re.compile(r'NT_STATUS_[A-Z0-9_]+')


def _component(value):
    if (not isinstance(value, str) or not value or value in ('.', '..')
            or value[-1] in ' .' or '/' in value or '\\' in value
            or _FORBIDDEN.search(value)):
        raise SMBError('invalid name')
    return value


def _parts(value):
    if not isinstance(value, str) or value.startswith(('/', '\\')):
        raise SMBError('invalid path')
    if not value:
        return []
    return [_component(part) for part in value.replace('\\', '/').split('/')]


def _quote(value):
    if not isinstance(value, str) or _FORBIDDEN.search(value):
        raise SMBError('invalid command argument')
    return '"' + value + '"'


def _category(output):
    text = output.upper()
    if any(s in text for s in ('LOGON_FAILURE', 'WRONG_PASSWORD', 'ACCOUNT_DISABLED', 'ACCOUNT_LOCKED', 'NO_SUCH_USER')):
        return 'auth'
    if any(s in text for s in ('CONNECTION_', 'NETWORK_', 'IO_TIMEOUT', 'HOST_UNREACHABLE', 'BAD_NETWORK_NAME', 'NO_LOGON_SERVERS')):
        return 'network'
    if any(s in text for s in ('FILE_BLOCKED', 'FILE_TYPE_NOT_ALLOWED')):
        return 'format'
    if 'ACCESS_DENIED' in text or 'PRIVILEGE_NOT_HELD' in text:
        return 'permission'
    return 'operation failed'


class SMBClient:
    def __init__(self, config, runner=subprocess.run):
        self.config = dict(config)
        self.runner = runner
        self._known_dirs = {}
        self._png_blocked = False

    def _validate_config(self):
        c = self.config
        if not c.get('password'):
            raise SMBError('auth not configured')
        for field in ('domain', 'username', 'password'):
            value = c.get(field, '')
            if not isinstance(value, str) or any(x in value for x in ('\n', '\r', '\0')):
                raise SMBError('invalid credentials')
        if not c.get('username'):
            raise SMBError('auth not configured')
        for field in ('server', 'share'):
            _component(c.get(field))
        return _parts(c.get('base_path', ''))

    @contextmanager
    def _auth_file(self):
        path = None
        try:
            directory = Path(self.config['private_dir'])
            info = directory.lstat()
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                raise SMBError('private directory')
            if os.name == 'posix' and (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077):
                raise SMBError('private directory permissions')
            fd, path = tempfile.mkstemp(prefix='smb-auth-', dir=str(directory))
            with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
                stream.write('username = ' + self.config['username'] + '\n')
                stream.write('password = ' + self.config['password'] + '\n')
                stream.write('domain = ' + self.config.get('domain', '') + '\n')
            yield path
        except SMBError:
            raise
        except (OSError, KeyError, ValueError):
            raise SMBError('private file') from None
        finally:
            if path is not None:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
                except OSError:
                    raise SMBError('private file cleanup') from None

    def _run(self, command):
        c = self.config
        env = dict(os.environ, LC_ALL='C', LANG='C')
        with self._auth_file() as auth:
            args = ['/usr/bin/smbclient', '//' + c['server'] + '/' + c['share'], '-A', auth, '-c', command]
            try:
                result = self.runner(
                    args, capture_output=True, text=True, errors='replace',
                    timeout=60, shell=False, env=env,
                )
            except subprocess.TimeoutExpired:
                raise SMBError('network timeout') from None
            except (OSError, subprocess.SubprocessError):
                raise SMBError('network unavailable') from None
            except Exception:
                raise SMBError('runner failure') from None
        output = (result.stdout or '') + '\n' + (result.stderr or '')
        if result.returncode != 0 or _STATUS.search(output.upper()):
            raise SMBError(_category(output))
        return result.stdout or ''

    def _cd(self, parts):
        return 'cd ' + _quote('\\'.join(parts)) + '; ' if parts else ''

    @staticmethod
    def _parse_listing(output):
        entries = {}
        for line in output.splitlines():
            if not line.strip() or 'blocks of size' in line.lower():
                continue
            match = _ROW.match(line)
            if not match:
                raise SMBError('unrecognized directory listing')
            name, attrs, size = match.groups()
            if name in ('.', '..'):
                continue
            key = name.casefold()
            if key in entries:
                raise SMBError('ambiguous directory listing')
            entries[key] = (name, 'D' in (attrs or ''), int(size))
        return entries

    def _list(self, parts):
        output = self._run(self._cd(parts) + 'ls')
        return self._parse_listing(output)

    @staticmethod
    def _dir_key(parts):
        return tuple(part.casefold() for part in parts)

    def _ensure_directory(self, parts):
        # The configured base must already exist and is never created here.
        base = self._validate_config()
        full = list(base) + list(parts)
        current = list(base)
        prefix_len = len(base)
        for idx in range(len(full), len(base) - 1, -1):
            cached = self._known_dirs.get(self._dir_key(full[:idx]))
            if cached is not None:
                current = list(cached)
                prefix_len = idx
                break
        for part in full[prefix_len:]:
            entries = self._list(current)
            entry = entries.get(part.casefold())
            if entry is None:
                output = self._run(self._cd(current) + 'mkdir ' + _quote(part) + '; ls')
                entries = self._parse_listing(output)
                entry = entries.get(part.casefold())
            if entry is None or not entry[1]:
                self._known_dirs.clear()
                raise SMBError('directory conflict')
            # SMB shares are case-insensitive; traverse using the actual remote folder name.
            current.append(entry[0])
            self._known_dirs[self._dir_key(current)] = list(current)
        if not parts:
            self._known_dirs.setdefault(self._dir_key(current), list(current))
        return current

    def test_connection(self):
        base = self._validate_config()
        self._list(base)

    def _file_size(self, path):
        try:
            return Path(path).stat().st_size
        except OSError:
            raise SMBError('local file unavailable') from None

    @contextmanager
    def _convert_png(self, local):
        path = None
        try:
            import cv2
            import numpy as np
            data = np.fromfile(str(local), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None:
                raise SMBError('format conversion')
            ok, encoded = cv2.imencode('.jpg', image)
            if not ok:
                raise SMBError('format conversion')
            fd, path = tempfile.mkstemp(prefix='smb-image-', suffix='.jpg', dir=self.config['private_dir'])
            with os.fdopen(fd, 'wb') as stream:
                stream.write(encoded.tobytes())
            yield Path(path)
        except SMBError:
            raise
        except Exception:
            raise SMBError('format conversion') from None
        finally:
            if path is not None:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
                except OSError:
                    raise SMBError('private file cleanup') from None

    def _put(self, local, directory, name):
        entries = self._list(directory)
        if name.casefold() in entries:
            raise SMBError('conflict')
        size = self._file_size(local)
        local_arg = str(local)
        # Backslashes in local names have ambiguous smbclient quoting semantics.
        if '\\' in local_arg:
            raise SMBError('invalid local path')
        try:
            self._run(self._cd(directory) + 'put ' + _quote(local_arg) + ' ' + _quote(name))
        except SMBError as exc:
            if exc.category in ('format', 'permission'):
                raise _PutRejected(exc.category) from None
            self._known_dirs.clear()
            raise
        entry = self._list(directory).get(name.casefold())
        if entry is None or entry[0].casefold() != name.casefold() or entry[1] or entry[2] != size:
            raise SMBError('size mismatch')
        return UploadResult(entry[0], size)

    def upload(self, local, remote_dir, desired_name, attempt):
        self._validate_config()
        parts = _parts(remote_dir)
        name = _component(desired_name)
        if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 0:
            raise SMBError('invalid attempt')
        self._file_size(local)
        stem, ext = os.path.splitext(name)
        if attempt:
            name = _component(stem + '_retry' + str(attempt) + ext)
        directory = self._ensure_directory(parts)
        converted_name = _component(stem + '_png' + (('_retry' + str(attempt)) if attempt else '') + '.jpg')
        if ext.lower() == '.png' and self._png_blocked:
            with self._convert_png(local) as converted:
                return self._put(converted, directory, converted_name)
        try:
            return self._put(local, directory, name)
        except _PutRejected as exc:
            if ext.lower() != '.png' or exc.category not in ('format', 'permission'):
                raise
        # A generic access denial can be caused by many policies. A successful
        # converted upload does not prove which server policy rejected PNG,
        # but lets subsequent PNGs in this same batch avoid redundant rejected puts.
        with self._convert_png(local) as converted:
            result = self._put(converted, directory, converted_name)
        self._png_blocked = True
        return result
