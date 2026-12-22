"""Administrator-only NAS configuration endpoints."""

import secrets
import socket
import ssl
import re
from pathlib import Path
from urllib.parse import urlsplit


_API = '/api/settings/nas'
_HEADERS = {'Cache-Control': 'no-store'}
_ISO_TS_RE = re.compile(r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?')
_ALLOWED_ERRORS = frozenset({
    'WAITING_CONFIG', 'TRACKING_FAILED', 'DB_UNAVAILABLE',
    'SCHEDULER_UNAVAILABLE', 'AUTH_FAILED', 'NETWORK_ERROR',
    'PERMISSION_DENIED', 'SOURCE_MISSING', 'SIZE_MISMATCH',
    'UPLOAD_FAILED',
})
_ALLOWED_STATES = frozenset({
    'db_unavailable', 'tracking_failed', 'scheduler_unavailable', 'quiesced',
    'paused', 'waiting_password', 'running', 'stale', 'degraded', 'healthy',
})
_ALLOWED_KINDS = frozenset({'overview', 'tile', 'side', 'within', 'edge'})
_ALLOWED_ISSUE_STATES = frozenset({'retry', 'blocked', 'missing'})
_SMB_ERROR_MESSAGES = {
    'auth': (400, 'NAS 帳號、網域或密碼驗證失敗，請確認憑證是否正確'),
    'auth not configured': (400, '請先設定 NAS 帳號與密碼'),
    'invalid credentials': (400, 'NAS 網域、帳號或密碼包含不合法字元'),
    'invalid name': (400, 'NAS 伺服器或 Share 名稱不合法'),
    'invalid path': (400, 'NAS 基礎路徑格式不合法'),
    'permission': (403, '帳號無權限存取指定的 Share 或基礎路徑'),
    'network': (502, '無法連線至 NAS 主機或找不到指定的 Share／基礎路徑'),
    'network timeout': (504, '連線至 NAS 逾時，請檢查網路或防火牆'),
    'network unavailable': (502, '系統無法執行 /usr/bin/smbclient，請確認已安裝 smbclient'),
    'unrecognized directory listing': (502, 'NAS 目錄回應格式無法解析，請檢查 smbclient 輸出'),
    'ambiguous directory listing': (502, 'NAS 目錄回應包含重複項目，無法安全比對'),
    'private directory': (500, '本機 NAS 私有目錄異常'),
    'private directory permissions': (500, '本機 NAS 私有目錄權限不符（須為 0700）'),
}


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


def _safe_ts(value):
    if isinstance(value, str) and _ISO_TS_RE.fullmatch(value):
        return value
    return None


def _status(db_path, private_dir, public_config=None):
    try:
        from capi_nas_worker import read_status
        try:
            data = read_status(db_path, private_dir, config=public_config)
        except TypeError:
            data = read_status(db_path, private_dir)
        if not isinstance(data, dict) or type(data.get('ready')) is not bool:
            raise ValueError('invalid status')
        # Only bounded, non-secret status data is sent to the browser.
        result = {'ready': data['ready']}
        state = data.get('state')
        if isinstance(state, str) and state in _ALLOWED_STATES:
            result['state'] = state
        if not result['ready']:
            result['message'] = '上傳狀態尚未就緒或無法讀取'
        for name in ('pending', 'success', 'last_batch_success', 'in_flight',
                     'retry', 'missing', 'blocked', 'pending_batches', 'running_batches',
                     'interval_minutes'):
            value = data.get(name)
            if type(value) is int and value >= 0:
                result[name] = value
        for name in ('run_now_queued', 'retry_failed_queued', 'quiesced'):
            value = data.get(name)
            if type(value) is bool:
                result[name] = value
        for name in ('last_run', 'last_tick', 'next_run'):
            ts = _safe_ts(data.get(name))
            if ts is not None:
                result[name] = ts
        scan = data.get('legacy_scan')
        if isinstance(scan, dict):
            stage = scan.get('stage')
            total_stages = scan.get('total_stages')
            done = scan.get('done')
            invalid_count = scan.get('invalid_count')
            if (type(stage) is int and stage >= 0 and type(total_stages) is int and total_stages > 0
                    and type(done) is bool and type(invalid_count) is int and invalid_count >= 0):
                result['legacy_scan'] = {
                    'stage': min(stage, total_stages),
                    'total_stages': total_stages,
                    'done': done,
                    'invalid_count': invalid_count,
                }
        issues = data.get('recent_issues')
        if isinstance(issues, list):
            safe_issues = []
            for item in issues[:15]:
                if not isinstance(item, dict):
                    continue
                rec_id = item.get('record_id')
                kind = item.get('kind')
                item_state = item.get('state')
                attempt = item.get('attempt')
                if (type(rec_id) is not int or rec_id < 0
                        or kind not in _ALLOWED_KINDS
                        or item_state not in _ALLOWED_ISSUE_STATES
                        or type(attempt) is not int or attempt < 0):
                    continue
                err = item.get('error', '')
                safe_issues.append({
                    'record_id': rec_id,
                    'glass_id': str(item.get('glass_id') or '')[:80],
                    'machine_no': str(item.get('machine_no') or '')[:40],
                    'kind': kind,
                    'state': item_state,
                    'attempt': attempt,
                    'error': err if isinstance(err, str) and err in _ALLOWED_ERRORS else '',
                    'updated_at': _safe_ts(item.get('updated_at')) or '',
                    'request_time': _safe_ts(item.get('request_time')) or '',
                })
            result['recent_issues'] = safe_issues
        errors = data.get('errors')
        if isinstance(errors, list):
            result['errors'] = [
                item if isinstance(item, str) and item in _ALLOWED_ERRORS else 'UPLOAD_FAILED'
                for item in errors[:20]
            ]
        return result
    except Exception:
        return {'ready': False, 'state': 'scheduler_unavailable', 'message': '上傳狀態尚未就緒或無法讀取'}


def dispatch(handler, method, path):
    routes = {
        ('GET', _API),
        ('POST', _API),
        ('POST', _API + '/test'),
        ('POST', _API + '/run-now'),
        ('POST', _API + '/retry-failed'),
        ('POST', _API + '/recover'),
    }
    if (method, path) not in routes:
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
        if path == _API + '/recover':
            if hasattr(handler.db, 'recover_nas_tracking') and callable(handler.db.recover_nas_tracking):
                info = handler.db.recover_nas_tracking()
            else:
                from capi_nas_state import reset_tracking_failure
                conn = handler.db._get_conn()
                try:
                    conn.execute('BEGIN IMMEDIATE')
                    info = reset_tracking_failure(conn)
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
                finally:
                    conn.close()
            try:
                from capi_nas_worker import request_clear_control_errors
                request_clear_control_errors(private_dir)
            except Exception:
                pass
            conn = handler.db._get_conn()
            try:
                defaults = _defaults(handler, config)
                try:
                    saved = config.read_config(private_dir, conn, defaults=defaults)
                    public = config.public_config(saved)
                except Exception:
                    public = None
            finally:
                conn.close()
            handler._send_json({
                'ok': True,
                'recovered': info,
                'status': _status(db_path, private_dir, public),
            }, headers=_HEADERS)
            return True

        conn = handler.db._get_conn()
        try:
            defaults = _defaults(handler, config)
            if method == 'POST' and path == _API:
                public = config.save_config(private_dir, conn, body, defaults=defaults)
                saved = None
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
                handler._send_json({
                    'config': public,
                    'status': _status(db_path, private_dir, public),
                    'csrf_token': csrf,
                }, headers=_HEADERS)
        elif path == _API:
            handler._send_json({
                'config': public,
                'status': _status(db_path, private_dir, public),
            }, headers=_HEADERS)
        elif path == _API + '/run-now':
            from capi_nas_worker import request_run_now
            request_run_now(private_dir)
            handler._send_json({
                'ok': True,
                'status': _status(db_path, private_dir, public),
            }, headers=_HEADERS)
        elif path == _API + '/retry-failed':
            from capi_nas_worker import request_retry_failed
            request_retry_failed(private_dir)
            handler._send_json({
                'ok': True,
                'status': _status(db_path, private_dir, public),
            }, headers=_HEADERS)
        else:
            if not saved.get('password'):
                handler._send_json({'error': '請先設定 NAS 密碼'}, status=400, headers=_HEADERS)
                return True
            from capi_nas_smb import SMBClient
            smb_error_cls = None
            try:
                from capi_nas_smb import SMBError as smb_error_cls
            except ImportError:
                smb_error_cls = None
            saved['private_dir'] = str(private_dir)
            try:
                SMBClient(saved).test_connection()
            except Exception as exc:
                if smb_error_cls is not None and isinstance(exc, smb_error_cls):
                    code, msg = _SMB_ERROR_MESSAGES.get(
                        getattr(exc, 'category', ''),
                        (502, 'NAS 連線測試失敗，請檢查主機、路徑與帳密'),
                    )
                    handler._send_json({'error': msg, 'category': getattr(exc, 'category', '')}, status=code, headers=_HEADERS)
                    return True
                raise
            handler._send_json({'ok': True}, headers=_HEADERS)
    except ValueError:
        handler._send_json({'error': '設定無效或站別尚未識別'}, status=400, headers=_HEADERS)
    except Exception:
        handler._send_json({'error': 'NAS 操作失敗，請檢查設定與狀態'}, status=500, headers=_HEADERS)
    return True
