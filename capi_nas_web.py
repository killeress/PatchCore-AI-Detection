"""Administrator-only NAS configuration endpoints."""

import secrets
import socket
import ssl
import re
from pathlib import Path
from urllib.parse import urlsplit


_API = '/api/settings/nas'
_HEADERS = {'Cache-Control': 'no-store'}


def authorize(user):
    if not user:
        return 401
    value = user.get('is_admin')
    return 200 if value is True or (type(value) is int and value == 1) else 403


def _session_csrf(handler, create=False):
    token = handler._settings_cookie_token()
    if not token:
        return None
    with handler._settings_session_lock:
        session = handler._settings_sessions.get(token)
        if session is None:
            return None
        if create and not session.get('nas_csrf'):
            session['nas_csrf'] = secrets.token_urlsafe(32)
        return session.get('nas_csrf')


def _same_origin(handler):
    origin = handler.headers.get('Origin')
    if origin is None:
        return True
    scheme = 'https' if isinstance(getattr(handler, 'connection', None), ssl.SSLSocket) else 'http'
    try:
        parsed = urlsplit(origin)
        expected = urlsplit(scheme + '://' + handler.headers.get('Host', ''))
        def identity(url):
            if not url.hostname or url.username is not None or url.password is not None:
                raise ValueError('invalid origin')
            return (url.scheme.lower(), url.hostname.lower(), url.port or (443 if url.scheme.lower() == 'https' else 80))
        return (not parsed.path and not parsed.query and not parsed.fragment
                and identity(parsed) == identity(expected))
    except ValueError:
        return False


def _defaults(handler, config_module):
    server = getattr(handler, '_capi_server_instance', None)
    config = getattr(server, 'server_config', {}) or {}
    facility = (config.get('mes_report') or {}).get('facility', '')
    try:
        return config_module.defaults(socket.gethostname(), facility)
    except ValueError:
        # An existing explicit configuration may still be read; never guess a site.
        return None


def _status(db_path, private_dir):
    try:
        from capi_nas_worker import read_status
        data = read_status(db_path, private_dir)
        if not isinstance(data, dict) or type(data.get('ready')) is not bool:
            raise ValueError('invalid status')
        # Only bounded, non-secret status data is sent to the browser.
        result = {'ready': data['ready']}
        if not result['ready']:
            result['message'] = '上傳狀態尚未就緒或無法讀取'
        for name in ('pending', 'success', 'retry', 'missing'):
            value = data.get(name)
            if type(value) is int and value >= 0:
                result[name] = value
        last_run = data.get('last_run')
        if isinstance(last_run, str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?', last_run):
            result['last_run'] = last_run
        errors = data.get('errors')
        if isinstance(errors, list):
            allowed = {'WAITING_CONFIG', 'TRACKING_FAILED', 'DB_UNAVAILABLE',
                       'SCHEDULER_UNAVAILABLE', 'AUTH_FAILED', 'NETWORK_ERROR',
                       'PERMISSION_DENIED', 'SOURCE_MISSING', 'SIZE_MISMATCH',
                       'UPLOAD_FAILED'}
            result['errors'] = [item if isinstance(item, str) and item in allowed else 'UPLOAD_FAILED' for item in errors[:20]]
        return result
    except Exception:
        return {'ready': False, 'message': '上傳狀態尚未就緒或無法讀取'}


def dispatch(handler, method, path):
    if (method, path) not in {('GET', _API), ('POST', _API), ('POST', _API + '/test')}:
        return False
    status = authorize(handler._current_settings_user())
    if status != 200:
        handler._send_json({'error': '請先登入' if status == 401 else '僅限管理員'}, status=status, headers=_HEADERS)
        return True
    if method == 'POST':
        media = handler.headers.get('Content-Type', '').split(';', 1)[0].strip().lower()
        if media != 'application/json':
            handler._send_json({'error': '需要 JSON'}, status=415, headers=_HEADERS)
            return True
        expected = _session_csrf(handler)
        supplied = handler.headers.get('X-CSRF-Token', '')
        if (not expected or not supplied.isascii()
                or not secrets.compare_digest(expected, supplied) or not _same_origin(handler)):
            handler._send_json({'error': '請求驗證失敗'}, status=403, headers=_HEADERS)
            return True
        body = handler._read_json_body()
        if body is None:
            return True
        if not isinstance(body, dict):
            handler._send_json({'error': '需要 JSON 物件'}, status=400, headers=_HEADERS)
            return True
    try:
        import capi_nas_config as config
        db_path = Path(handler.db.db_path)
        private_dir = db_path.parent / '.capi-nas-state'
        conn = handler.db._get_conn()
        try:
            defaults = _defaults(handler, config)
            if method == 'POST' and path == _API:
                public = config.save_config(private_dir, conn, body, defaults=defaults)
            else:
                saved = config.read_config(private_dir, conn, defaults=defaults)
                public = config.public_config(saved)
        finally:
            conn.close()
        if method == 'GET':
            csrf = _session_csrf(handler, create=True)
            if not csrf:
                handler._send_json({'error': '請先登入'}, status=401, headers=_HEADERS)
            else:
                handler._send_json({'config': public, 'status': _status(db_path, private_dir), 'csrf_token': csrf}, headers=_HEADERS)
        elif path == _API:
            handler._send_json({'config': public}, headers=_HEADERS)
        else:
            if not saved.get('password'):
                handler._send_json({'error': '請先設定 NAS 密碼'}, status=400, headers=_HEADERS)
                return True
            from capi_nas_smb import SMBClient
            saved['private_dir'] = str(private_dir)
            SMBClient(saved).test_connection()
            handler._send_json({'ok': True}, headers=_HEADERS)
    except ValueError:
        handler._send_json({'error': '設定無效或站別尚未識別'}, status=400, headers=_HEADERS)
    except Exception:
        handler._send_json({'error': 'NAS 操作失敗，請檢查設定與狀態'}, status=500, headers=_HEADERS)
    return True
