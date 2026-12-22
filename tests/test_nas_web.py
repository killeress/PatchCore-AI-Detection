import copy
from html.parser import HTMLParser
import json
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest


class FakeConnection:
    def close(self):
        pass


class Handler:
    _settings_session_lock = threading.Lock()

    def __init__(self, user=None, token='session-a'):
        self.user = user
        self.token = token
        self._settings_sessions = {token: {}}
        self.headers = {'Host': 'example.test'}
        self.db = types.SimpleNamespace(db_path=Path('fake') / 'db.sqlite', _get_conn=FakeConnection)
        self._capi_server_instance = types.SimpleNamespace(server_config={'mes_report': {'facility': 'MOD1'}})
        self.body = {}
        self.response = None

    def _current_settings_user(self):
        return self.user

    def _settings_cookie_token(self):
        return self.token

    def _send_json(self, payload, status=200, **kwargs):
        self.response = (status, payload, kwargs)

    def _read_json_body(self):
        return self.body


@pytest.fixture
def dependencies(monkeypatch):
    stored = {'server': 'saved-server', 'password': 'fixture-secret', 'enabled_types': {'overview': True}}
    calls = []
    config = types.ModuleType('capi_nas_config')
    config.defaults = lambda hostname, facility: {}
    config.read_config = lambda private_dir, conn, **kw: copy.deepcopy(stored)
    def save(private_dir, conn, patch, **kw):
        calls.append(('save', copy.deepcopy(patch)))
        stored.update({k: v for k, v in patch.items() if k != 'password' or v})
        return config.public_config(stored)
    config.save_config = save
    config.public_config = lambda obj: {**{k: v for k, v in obj.items() if k != 'password'}, 'password_configured': bool(obj.get('password'))}
    smb = types.ModuleType('capi_nas_smb')
    class SMBClient:
        def __init__(self, settings):
            calls.append(('connect', copy.deepcopy(settings)))
        def test_connection(self):
            return True
    smb.SMBClient = SMBClient
    worker = types.ModuleType('capi_nas_worker')
    worker.read_status = lambda *args: {'ready': False}
    monkeypatch.setitem(sys.modules, 'capi_nas_config', config)
    monkeypatch.setitem(sys.modules, 'capi_nas_smb', smb)
    monkeypatch.setitem(sys.modules, 'capi_nas_worker', worker)
    return stored, calls


def run(handler, method, path='/api/settings/nas'):
    import capi_nas_web
    assert capi_nas_web.dispatch(handler, method, path)
    return handler.response


def test_only_admin_authorizes():
    from capi_nas_web import authorize
    assert [authorize(u) for u in (None, {'is_admin': False, 'can_manage_accounts': True}, {'is_admin': True}, {'is_admin': 'false'}, {'is_admin': 1})] == [401, 403, 200, 403, 200]


@pytest.mark.parametrize('method,path', [('GET', '/api/settings/nas'), ('POST', '/api/settings/nas'), ('POST', '/api/settings/nas/test')])
@pytest.mark.parametrize('user,expected', [(None, 401), ({'is_admin': False}, 403), ({'can_manage_accounts': True}, 403)])
def test_each_endpoint_rejects_non_admin(method, path, user, expected, dependencies):
    h = Handler(user)
    assert run(h, method, path)[0] == expected
    assert dependencies[1] == []


def admin():
    return Handler({'is_admin': True})


def get_token(h):
    status, payload, _ = run(h, 'GET')
    assert status == 200
    assert 'fixture-secret' not in str(payload)
    assert payload['config']['password_configured']
    assert payload['status']['ready'] is False
    return payload['csrf_token']


def test_admin_get_and_same_origin_save_and_test(dependencies):
    h = admin()
    token = get_token(h)
    h.headers.update({'Content-Type': 'application/json', 'Origin': 'http://example.test', 'X-CSRF-Token': token})
    h.body = {'server': 'new-server', 'password': ''}
    assert run(h, 'POST')[0] == 200
    assert dependencies[0]['password'] == 'fixture-secret'
    h.body = {'server': 'unsaved-evil'}
    assert run(h, 'POST', '/api/settings/nas/test')[0] == 200
    assert dependencies[1][-1][1]['server'] == 'new-server'


@pytest.mark.parametrize('headers', [
    {'Content-Type': 'application/json'},
    {'Content-Type': 'application/json', 'X-CSRF-Token': 'fake'},
    {'Content-Type': 'text/plain', 'X-CSRF-Token': 'TOKEN'},
    {'Content-Type': 'application/json', 'X-CSRF-Token': 'TOKEN', 'Origin': 'http://evil.test'},
])
@pytest.mark.parametrize('path', ['/api/settings/nas', '/api/settings/nas/test'])
def test_bad_post_cannot_save_or_connect(headers, path, dependencies):
    h = admin()
    token = get_token(h)
    h.headers.update({k: v.replace('TOKEN', token) for k, v in headers.items()})
    h.body = {'server': 'changed'}
    assert run(h, 'POST', path)[0] in (403, 415)
    assert dependencies[1] == []


def test_csrf_is_session_bound(dependencies):
    h1 = admin()
    token = get_token(h1)
    h2 = Handler({'is_admin': True}, 'session-b')
    get_token(h2)
    h2.headers.update({'Content-Type': 'application/json', 'X-CSRF-Token': token})
    assert run(h2, 'POST')[0] == 403
    assert dependencies[1] == []


def test_dependency_exception_does_not_disclose_secret(dependencies, monkeypatch):
    import capi_nas_config
    def fail(*args, **kwargs):
        raise RuntimeError('fixture-secret')
    monkeypatch.setattr(capi_nas_config, 'read_config', fail)
    h = admin()
    status, payload, _ = run(h, 'GET')
    assert status == 500
    assert 'fixture-secret' not in str(payload)


def test_non_ascii_csrf_is_rejected_without_exception(dependencies):
    h = admin()
    get_token(h)
    h.headers.update({'Content-Type': 'application/json', 'X-CSRF-Token': '偽造'})
    assert run(h, 'POST')[0] == 403
    assert dependencies[1] == []


def test_worker_not_ready_never_reported_as_ready(dependencies, monkeypatch):
    worker = types.ModuleType('capi_nas_worker')
    worker.read_status = lambda *args: {'ready': False, 'errors': ['TRACKING_FAILED', 'fixture-secret']}
    monkeypatch.setitem(sys.modules, 'capi_nas_worker', worker)
    status, payload, headers = run(admin(), 'GET')
    assert status == 200
    assert payload['status']['ready'] is False
    assert payload['status']['errors'] == ['TRACKING_FAILED', 'UPLOAD_FAILED']
    assert 'fixture-secret' not in str(payload)
    assert 'Access-Control-Allow-Origin' not in headers.get('headers', {})


def test_worker_ready_counts_and_errors_are_bounded(dependencies, monkeypatch):
    worker = types.ModuleType('capi_nas_worker')
    worker.read_status = lambda *args: {'ready': True, 'last_run': '2026-12-21T10:00:00', 'pending': 2, 'success': 4, 'retry': 3, 'missing': 1, 'errors': ['NETWORK_ERROR', 'fixture-secret']}
    monkeypatch.setitem(sys.modules, 'capi_nas_worker', worker)
    status, payload, _ = run(admin(), 'GET')
    assert status == 200
    result = payload['status']
    assert result['ready'] is True
    assert [result[k] for k in ('pending', 'success', 'retry', 'missing')] == [2, 4, 3, 1]
    assert result['last_run'] == '2026-12-21T10:00:00'
    assert len(result['errors']) == 2
    assert result['errors'] == ['NETWORK_ERROR', 'UPLOAD_FAILED']
    assert 'fixture-secret' not in str(payload)


def test_test_connection_exception_is_redacted(dependencies, monkeypatch):
    import capi_nas_smb
    def fail(self):
        raise RuntimeError('fixture-secret')
    monkeypatch.setattr(capi_nas_smb.SMBClient, 'test_connection', fail)
    h = admin()
    token = get_token(h)
    h.headers.update({'Content-Type': 'application/json', 'X-CSRF-Token': token})
    status, payload, _ = run(h, 'POST', '/api/settings/nas/test')
    assert status == 500
    assert 'fixture-secret' not in str(payload)


def test_missing_saved_password_never_starts_connection(dependencies):
    dependencies[0]['password'] = ''
    h = admin()
    status, payload, _ = run(h, 'GET')
    assert status == 200 and not payload['config']['password_configured']
    h.headers.update({'Content-Type': 'application/json', 'X-CSRF-Token': payload['csrf_token']})
    assert run(h, 'POST', '/api/settings/nas/test')[0] == 400
    assert dependencies[1] == []


@pytest.mark.parametrize('user,visible', [
    ({'is_admin': True}, True), ({'is_admin': 1}, True),
    ({'is_admin': False, 'can_manage_accounts': True}, False),
    ({'is_admin': 'false'}, False),
])
def test_template_nas_panel_is_only_rendered_for_admin(user, visible):
    from jinja2 import Environment, FileSystemLoader
    env = Environment(loader=FileSystemLoader('templates'), autoescape=True)
    rendered = env.get_template('settings.html').render(settings_user=user, station_name='CAPI', app_version={'version': 'test'})
    assert ('id="nas-settings"' in rendered) is visible
    if visible:
        assert 'name="password" type="password"' in rendered
        assert 'name="overview" type="checkbox" checked' in rendered
        assert 'name="edge" type="checkbox" checked' not in rendered


@pytest.mark.parametrize('user,visible', [
    ({'is_admin': True, 'can_manage_accounts': True}, True),
    ({'is_admin': 1, 'can_manage_accounts': False}, True),
    ({'is_admin': False, 'can_manage_accounts': True}, False),
    ({'is_admin': 'false', 'can_manage_accounts': True}, False),
])
def test_nas_form_belongs_to_a_separate_admin_tab(user, visible):
    from jinja2 import Environment, FileSystemLoader

    class Structure(HTMLParser):
        voids = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'}

        def __init__(self):
            super().__init__()
            self.stack = []
            self.elements = {}

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            identifier = attrs.get('id')
            if identifier in {'pane-nas', 'nas-form'}:
                self.elements[identifier] = (attrs, tuple(self.stack))
            if tag not in self.voids:
                self.stack.append((tag, identifier))

        def handle_endtag(self, tag):
            for index in range(len(self.stack) - 1, -1, -1):
                if self.stack[index][0] == tag:
                    del self.stack[index:]
                    break

    rendered = Environment(loader=FileSystemLoader('templates'), autoescape=True).get_template('settings.html').render(
        settings_user=user, station_name='CAPI', app_version={'version': 'test'})
    structure = Structure()
    structure.feed(rendered)
    assert ('pane-nas' in structure.elements) is visible
    assert ('nas-form' in structure.elements) is visible
    if visible:
        pane_attrs, _ = structure.elements['pane-nas']
        assert 'settings-tab-pane-block' in pane_attrs.get('class', '').split()
        assert 'active' not in pane_attrs.get('class', '').split()
        form_ancestors = {identifier for _, identifier in structure.elements['nas-form'][1]}
        assert 'pane-nas' in form_ancestors
        assert 'settings-grid' not in form_ancestors


def test_nas_image_type_choices_have_an_accessible_group():
    from jinja2 import Environment, FileSystemLoader

    class Groups(HTMLParser):
        def __init__(self):
            super().__init__()
            self.depth = 0
            self.grouped = set()

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == 'fieldset':
                self.depth += 1
            elif tag == 'input' and attrs.get('type') == 'checkbox' and self.depth:
                self.grouped.add(attrs.get('name'))

        def handle_endtag(self, tag):
            if tag == 'fieldset':
                self.depth -= 1

    rendered = Environment(loader=FileSystemLoader('templates'), autoescape=True).get_template('_nas_settings.html').render()
    groups = Groups()
    groups.feed(rendered)
    assert {'overview', 'tile', 'side', 'within', 'edge'} <= groups.grouped


def test_nas_section_has_an_accessible_heading():
    from jinja2 import Environment, FileSystemLoader

    class Headings(HTMLParser):
        def __init__(self):
            super().__init__()
            self.elements = {}

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if attrs.get('id') in {'nas-settings', 'nas-title'}:
                self.elements[attrs['id']] = (tag, attrs)

    rendered = Environment(loader=FileSystemLoader('templates'), autoescape=True).get_template('_nas_settings.html').render()
    headings = Headings()
    headings.feed(rendered)
    assert headings.elements['nas-settings'][1].get('aria-labelledby') == 'nas-title'
    assert headings.elements['nas-title'][0] in {'h2', 'h3'}


def test_nas_master_switch_is_enabled_by_default_and_explains_pause_behavior():
    from jinja2 import Environment, FileSystemLoader

    rendered = Environment(loader=FileSystemLoader('templates'), autoescape=True).get_template('_nas_settings.html').render()
    marker = 'class="switch"'
    assert marker in rendered
    assert 'name="enabled" type="checkbox" checked' in rendered
    assert '<span class="slider"></span>' in rendered
    assert '啟用 NAS 上傳' in rendered
    for detail in ('繼續追蹤記錄', '保留上傳隊列', '不會連線 SMB', '重新啟用後繼續待傳'):
        assert detail in rendered


def test_nas_image_types_show_source_format_and_scope_details():
    from jinja2 import Environment, FileSystemLoader

    class TypeDetails(HTMLParser):
        def __init__(self):
            super().__init__()
            self.current = None
            self.details = {}
            self.inputs = {}

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == 'article' and attrs.get('data-nas-kind'):
                self.current = attrs['data-nas-kind']
                self.details[self.current] = []
            if tag == 'input' and attrs.get('name') in {'overview', 'tile', 'side', 'within', 'edge'}:
                self.inputs[attrs['name']] = attrs

        def handle_enddata(self, data):
            pass

        def handle_data(self, data):
            if self.current and data.strip():
                self.details[self.current].append(data.strip())

        def handle_endtag(self, tag):
            if tag == 'article':
                self.current = None

    rendered = Environment(loader=FileSystemLoader('templates'), autoescape=True).get_template('_nas_settings.html').render()
    details = TypeDetails()
    details.feed(rendered)
    assert set(details.inputs) == {'overview', 'tile', 'side', 'within', 'edge'}
    assert set(details.details) == set(details.inputs)
    text = {kind: ' '.join(parts) for kind, parts in details.details.items()}
    assert 'image_results.heatmap_path' in text['overview']
    assert 'tile_results.heatmap_path' in text['tile']
    assert 'artifacts' in text['side'] and 'JPG' in text['side']
    assert "source='inference'" in text['within'] and 'visuals[*].urls' in text['within']
    assert 'edge_defect_results.heatmap_path' in text['edge']
    assert '已有異常 Tile 或邊緣缺陷' in text['overview']
    assert details.inputs['overview'].get('aria-describedby') == 'nas-type-overview-description'
    assert all(details.inputs[kind].get('type') == 'checkbox' for kind in details.inputs)


def test_nas_image_type_labels_match_operator_terms():
    from jinja2 import Environment, FileSystemLoader

    rendered = Environment(loader=FileSystemLoader('templates'), autoescape=True).get_template('_nas_settings.html').render()
    for label in ('整片異常總覽圖', '異常 Tile 熱力細節圖', '側拍白點檢查圖',
                  '規格內自動檢核圖', '邊緣缺陷檢出圖'):
        assert label in rendered


def test_nas_type_cards_define_narrow_screen_layout_and_long_field_wrapping():
    rendered = (Path(__file__).resolve().parents[1] / 'templates' / '_nas_settings.html').read_text(encoding='utf-8')
    assert 'grid-template-columns: repeat(2, minmax(0, 1fr))' in rendered
    assert '@media (max-width: 560px)' in rendered
    assert '#nas-settings .nas-type-field' in rendered
    assert 'overflow-wrap: anywhere' in rendered


@pytest.mark.parametrize('ready', [True, False])
def test_nas_status_displays_individual_metrics_or_not_ready_message(ready):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for the settings JavaScript check')
    template = (Path(__file__).resolve().parents[1] / 'templates' / '_nas_settings.html').read_text(encoding='utf-8')
    source = template.split('<script>', 1)[1].split('</script>', 1)[0]
    response = {
        'config': {'enabled': True, 'server': '127.0.0.1', 'share': 'DEMO$', 'base_path': 'demo', 'domain': 'DEMO',
                   'username': 'demo', 'interval_minutes': 30, 'password_configured': True,
                   'enabled_types': {'overview': True, 'tile': True, 'side': True, 'within': True, 'edge': False},
                   'judgment_filter': 'all', 'judgment_values': [],
                   'history': False, 'backfill_start_date': '', 'backfill_end_date': ''},
        'csrf_token': 'fixture',
        'status': {'ready': ready, 'state': 'degraded' if ready else 'scheduler_unavailable',
                   'last_run': '2026-01-01T10:30:00.123456', 'last_tick': '2026-01-01T10:40:00',
                   'next_run': '2026-01-01T11:00:00',
                   'pending': 3, 'success': 12, 'last_batch_success': 4, 'in_flight': 1,
                   'retry': 1, 'missing': 2, 'blocked': 5,
                   'errors': ['NETWORK_ERROR'], 'message': '上傳狀態尚未就緒',
                   'recent_issues': [
                       {'record_id': 99, 'glass_id': 'PID99', 'machine_no': 'CAPI01', 'kind': 'within',
                        'state': 'blocked', 'attempt': 5, 'error': 'NETWORK_ERROR',
                        'updated_at': '2026-01-01T10:30:00', 'request_time': '2026-01-01 10:00:00'},
                   ]},
    }
    harness = r'''
const assert = require('node:assert/strict');
class Element {
  constructor() { this.children = []; this._text = ''; this.className = ''; this.hidden = false; this.disabled = false; }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
  appendChild(child) { this.children.push(child); return child; }
  addEventListener() {}
}
const names = ['enabled','server','share','base_path','domain','username','password','interval_minutes',
                'overview','tile','side','within','edge','history'];
const form = new Element(); form.elements = Object.fromEntries(names.map(name => [name, new Element()]));
const nodes = {'nas-form':form, 'nas-result':new Element(), 'nas-status':new Element(),
               'nas-state-pill':new Element(), 'nas-password-state':new Element(), 'nas-test':new Element(),
               'nas-refresh':new Element(), 'nas-run-now':new Element(), 'nas-retry-failed':new Element(),
               'nas-recover':new Element()};
global.document = {getElementById:id => nodes[id], createElement:() => new Element()};
const response = RESPONSE;
global.fetch = async () => ({ok:true, json:async () => response});
'''.replace('RESPONSE', json.dumps(response, ensure_ascii=True))
    check = r'''
setTimeout(() => {
  const status = nodes['nas-status'];
  const errBox = status.children.find(child => child.className === 'nas-status-errors');
  assert.ok(errBox && errBox.textContent.includes('NAS 網路連線異常') && errBox.textContent.includes('NETWORK_ERROR'));
  if (!response.status.ready) {
    assert.ok(status.textContent.includes('上傳狀態尚未就緒'));
    assert.equal(nodes['nas-state-pill'].textContent, '● 排程尚未啟動');
  } else {
    const sched = status.children.find(child => child.className === 'nas-status-schedule');
    assert.ok(sched && sched.textContent.includes('2026-01-01 10:30:00') && !sched.textContent.includes('.123456'));
    const metrics = status.children.find(child => child.className === 'nas-metrics');
    assert.ok(metrics, 'ready status must contain individually readable metrics');
    const pairs = metrics.children.map(item => [item.children[0].textContent, item.children[1].textContent]);
    assert.deepEqual(pairs, [['累計成功','12'], ['待傳','3'], ['上傳中','1'], ['待重試','1'], ['缺檔','2'], ['永久阻擋','5']]);
    assert.equal(metrics.children[0].children[2].textContent, '本批 +4');
    const issues = status.children.find(child => child.className === 'nas-issues-wrap');
    assert.ok(issues && issues.textContent.includes('PID99') && issues.textContent.includes('永久阻擋'));
    assert.equal(nodes['nas-retry-failed'].hidden, false);
  }
}, 0);
'''
    result = subprocess.run([node, '-e', harness + source + check], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('phase', ['load', 'save'])
def test_nas_late_response_does_not_overwrite_edits(phase):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for the settings JavaScript check')
    template = (Path(__file__).resolve().parents[1] / 'templates' / '_nas_settings.html').read_text(encoding='utf-8')
    source = template.split('<script>', 1)[1].split('</script>', 1)[0]
    response = {
        'config': {'server': 'saved-server', 'share': 'DEMO$', 'base_path': 'saved-path', 'domain': 'DEMO',
                   'username': 'saved-user', 'interval_minutes': 30, 'password_configured': True,
                   'enabled_types': {'overview': True, 'tile': True, 'side': True, 'within': True, 'edge': False},
                   'history': False},
        'csrf_token': 'fixture', 'status': {'ready': False, 'errors': []},
    }
    harness = r'''
const assert = require('node:assert/strict');
class Element {
  constructor() { this.children=[]; this._text=''; this.value=''; this.checked=false; this.listeners={}; }
  set textContent(value) { this._text=String(value); this.children=[]; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
  appendChild(child) { this.children.push(child); return child; }
  addEventListener(name, callback) { this.listeners[name]=callback; }
}
const names=['enabled','server','share','base_path','domain','username','password','interval_minutes',
             'overview','tile','side','within','edge','history'];
const form=new Element(); form.elements=Object.fromEntries(names.map(name=>[name,new Element()]));
const nodes={'nas-form':form,'nas-result':new Element(),'nas-status':new Element(),
             'nas-password-state':new Element(),'nas-test':new Element()};
global.document={getElementById:id=>nodes[id],createElement:()=>new Element()};
const deferred=[];
global.fetch=(url, options)=>new Promise((resolve)=>deferred.push({url,options,resolve}));
const phase=PHASE;
const saved=RESPONSE;
setTimeout(async()=>{
  if (phase === 'load') {
    form.elements.server.value='draft-server';
    form.listeners.input();
    deferred[0].resolve({ok:true,json:async()=>saved});
    await new Promise(resolve=>setTimeout(resolve,0));
    assert.equal(form.elements.server.value,'draft-server');
  } else {
    deferred[0].resolve({ok:true,json:async()=>saved});
    await new Promise(resolve=>setTimeout(resolve,0));
    form.elements.server.value='submitted-server';
    form.listeners.input();
    await form.listeners.submit({preventDefault(){}});
    assert.equal(deferred.length,2);
    form.elements.server.value='newer-draft';
    form.listeners.input();
    deferred[1].resolve({ok:true,json:async()=>({config:{...saved.config,password_configured:true}})});
    await new Promise(resolve=>setTimeout(resolve,0));
    assert.equal(form.elements.server.value,'newer-draft');
  }
},0);
'''.replace('PHASE', json.dumps(phase)).replace('RESPONSE', json.dumps(response, ensure_ascii=True))
    result = subprocess.run([node, '-e', harness + source], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('category,expected_status,expected_keyword', [
    ('auth', 400, '驗證失敗'),
    ('permission', 403, '權限'),
    ('network timeout', 504, '逾時'),
    ('network unavailable', 502, 'smbclient'),
])
def test_test_connection_reports_specific_smb_error_category_without_secrets(
    dependencies, monkeypatch, category, expected_status, expected_keyword
):
    import capi_nas_smb

    class FakeSMBError(RuntimeError):
        def __init__(self, cat):
            self.category = cat
            super().__init__('fixture-secret')

    monkeypatch.setattr(capi_nas_smb, 'SMBError', FakeSMBError, raising=False)

    def fail(self):
        raise FakeSMBError(category)

    monkeypatch.setattr(capi_nas_smb.SMBClient, 'test_connection', fail)
    h = admin()
    token = get_token(h)
    h.headers.update({'Content-Type': 'application/json', 'X-CSRF-Token': token})
    status, payload, _ = run(h, 'POST', '/api/settings/nas/test')
    assert status == expected_status
    assert expected_keyword in payload['error']
    assert 'fixture-secret' not in str(payload)


@pytest.mark.parametrize('path', [
    '/api/settings/nas/run-now',
    '/api/settings/nas/retry-failed',
    '/api/settings/nas/recover',
])
def test_control_endpoints_require_admin_and_csrf(path, dependencies, monkeypatch):
    import capi_nas_worker

    called = []
    monkeypatch.setattr(capi_nas_worker, 'request_run_now', lambda p: called.append(('run_now', p)), raising=False)
    monkeypatch.setattr(capi_nas_worker, 'request_retry_failed', lambda p: called.append(('retry', p)), raising=False)
    monkeypatch.setattr(capi_nas_worker, 'request_clear_control_errors', lambda p: called.append(('clear', p)), raising=False)

    # Non-admin rejected
    h_non = Handler({'is_admin': False})
    assert run(h_non, 'POST', path)[0] == 403
    assert called == []

    # Admin without CSRF rejected
    h = admin()
    token = get_token(h)
    h.headers.update({'Content-Type': 'application/json'})
    assert run(h, 'POST', path)[0] == 403
    assert called == []

    # Admin with valid CSRF succeeds
    h.db.recover_nas_tracking = lambda: {'boundary_event_id': 5, 'cleared_dirty_scopes': 1}
    h.headers['X-CSRF-Token'] = token
    status, payload, _ = run(h, 'POST', path)
    assert status == 200
    assert payload['ok'] is True
    assert 'status' in payload


def test_template_contains_judgment_filter_backfill_dates_and_status_toolbar():
    rendered = (Path(__file__).resolve().parents[1] / 'templates' / '_nas_settings.html').read_text(encoding='utf-8')
    for token in (
        'name="judgment_filter"', 'value="ng_only"', 'value="custom"',
        'name="backfill_start_date"', 'name="backfill_end_date"',
        'id="nas-refresh"', 'id="nas-run-now"', 'id="nas-retry-failed"', 'id="nas-recover"',
        '上傳狀態概覽',
    ):
        assert token in rendered


@pytest.mark.parametrize('enabled', [True, False])
def test_nas_master_switch_loads_and_saves_boolean_unchanged(enabled):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for the settings JavaScript check')
    template = (Path(__file__).resolve().parents[1] / 'templates' / '_nas_settings.html').read_text(encoding='utf-8')
    source = template.split('<script>', 1)[1].split('</script>', 1)[0]
    response = {
        'config': {'enabled': enabled, 'server': 'saved-server', 'interval_minutes': 30,
                   'enabled_types': {}, 'history': False, 'password_configured': False},
        'csrf_token': 'fixture', 'status': {'ready': False, 'errors': []},
    }
    harness = r'''
const assert = require('node:assert/strict');
class Element {
  constructor() { this.children=[]; this._text=''; this.value=''; this.checked=false; this.listeners={}; }
  set textContent(value) { this._text=String(value); this.children=[]; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
  appendChild(child) { this.children.push(child); return child; }
  addEventListener(name, callback) { this.listeners[name]=callback; }
}
const names=['enabled','server','share','base_path','domain','username','password','interval_minutes',
            'overview','tile','side','within','edge','history'];
const form=new Element(); form.elements=Object.fromEntries(names.map(name=>[name,new Element()]));
const nodes={'nas-form':form,'nas-result':new Element(),'nas-status':new Element(),
             'nas-password-state':new Element(),'nas-test':new Element()};
global.document={getElementById:id=>nodes[id],createElement:()=>new Element()};
const initial=RESPONSE;
const requests=[];
global.fetch=(url, options={})=>{
  requests.push({url, options});
  return Promise.resolve({ok:true,json:async()=>initial});
};
setTimeout(async()=>{
  await new Promise(resolve=>setTimeout(resolve,0));
  assert.equal(form.elements.enabled.checked, initial.config.enabled);
  await form.listeners.submit({preventDefault(){}});
  assert.equal(requests.length,2);
  const payload=JSON.parse(requests[1].options.body);
  assert.equal(payload.enabled, initial.config.enabled);
},0);
'''.replace('RESPONSE', json.dumps(response, ensure_ascii=True))
    result = subprocess.run([node, '-e', harness + source], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('category,expected_status,expected_keyword', [
    ('auth', 400, '驗證失敗'),
    ('permission', 403, '權限'),
    ('network timeout', 504, '逾時'),
    ('network unavailable', 502, 'smbclient'),
])
def test_test_connection_reports_specific_smb_error_category_without_secrets(
    dependencies, monkeypatch, category, expected_status, expected_keyword
):
    import capi_nas_smb

    class FakeSMBError(RuntimeError):
        def __init__(self, cat):
            self.category = cat
            super().__init__('fixture-secret')

    monkeypatch.setattr(capi_nas_smb, 'SMBError', FakeSMBError, raising=False)

    def fail(self):
        raise FakeSMBError(category)

    monkeypatch.setattr(capi_nas_smb.SMBClient, 'test_connection', fail)
    h = admin()
    token = get_token(h)
    h.headers.update({'Content-Type': 'application/json', 'X-CSRF-Token': token})
    status, payload, _ = run(h, 'POST', '/api/settings/nas/test')
    assert status == expected_status
    assert expected_keyword in payload['error']
    assert 'fixture-secret' not in str(payload)


@pytest.mark.parametrize('path', [
    '/api/settings/nas/run-now',
    '/api/settings/nas/retry-failed',
    '/api/settings/nas/recover',
])
def test_control_endpoints_require_admin_and_csrf(path, dependencies, monkeypatch):
    import capi_nas_worker

    called = []
    monkeypatch.setattr(capi_nas_worker, 'request_run_now', lambda p: called.append(('run_now', p)), raising=False)
    monkeypatch.setattr(capi_nas_worker, 'request_retry_failed', lambda p: called.append(('retry', p)), raising=False)
    monkeypatch.setattr(capi_nas_worker, 'request_clear_control_errors', lambda p: called.append(('clear', p)), raising=False)

    # Non-admin rejected
    h_non = Handler({'is_admin': False})
    assert run(h_non, 'POST', path)[0] == 403
    assert called == []

    # Admin without CSRF rejected
    h = admin()
    token = get_token(h)
    h.headers.update({'Content-Type': 'application/json'})
    assert run(h, 'POST', path)[0] == 403
    assert called == []

    # Admin with valid CSRF succeeds
    h.db.recover_nas_tracking = lambda: {'boundary_event_id': 5, 'cleared_dirty_scopes': 1}
    h.headers['X-CSRF-Token'] = token
    status, payload, _ = run(h, 'POST', path)
    assert status == 200
    assert payload['ok'] is True
    assert 'status' in payload


def test_template_contains_judgment_filter_backfill_dates_and_status_toolbar():
    rendered = (Path(__file__).resolve().parents[1] / 'templates' / '_nas_settings.html').read_text(encoding='utf-8')
    for token in (
        'name="judgment_filter"', 'value="ng_only"', 'value="custom"',
        'name="backfill_start_date"', 'name="backfill_end_date"',
        'id="nas-refresh"', 'id="nas-run-now"', 'id="nas-retry-failed"', 'id="nas-recover"',
        '上傳狀態概覽',
    ):
        assert token in rendered


def test_nas_master_switch_defaults_true_when_config_omits_enabled():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for the settings JavaScript check')
    template = (Path(__file__).resolve().parents[1] / 'templates' / '_nas_settings.html').read_text(encoding='utf-8')
    source = template.split('<script>', 1)[1].split('</script>', 1)[0]
    response = {
        'config': {'server': 'saved-server', 'interval_minutes': 30, 'enabled_types': {},
                   'history': False, 'password_configured': False},
        'csrf_token': 'fixture', 'status': {'ready': False, 'errors': []},
    }
    harness = r'''
const assert = require('node:assert/strict');
class Element {
  constructor() { this.children=[]; this._text=''; this.value=''; this.checked=false; this.listeners={}; }
  set textContent(value) { this._text=String(value); this.children=[]; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
  appendChild(child) { this.children.push(child); return child; }
  addEventListener(name, callback) { this.listeners[name]=callback; }
}
const names=['enabled','server','share','base_path','domain','username','password','interval_minutes',
            'overview','tile','side','within','edge','history'];
const form=new Element(); form.elements=Object.fromEntries(names.map(name=>[name,new Element()]));
const nodes={'nas-form':form,'nas-result':new Element(),'nas-status':new Element(),
             'nas-password-state':new Element(),'nas-test':new Element()};
global.document={getElementById:id=>nodes[id],createElement:()=>new Element()};
const response=RESPONSE;
global.fetch=async()=>({ok:true,json:async()=>response});
setTimeout(()=>assert.equal(form.elements.enabled.checked,true),0);
'''.replace('RESPONSE', json.dumps(response, ensure_ascii=True))
    result = subprocess.run([node, '-e', harness + source], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('category,expected_status,expected_keyword', [
    ('auth', 400, '驗證失敗'),
    ('permission', 403, '權限'),
    ('network timeout', 504, '逾時'),
    ('network unavailable', 502, 'smbclient'),
])
def test_test_connection_reports_specific_smb_error_category_without_secrets(
    dependencies, monkeypatch, category, expected_status, expected_keyword
):
    import capi_nas_smb

    class FakeSMBError(RuntimeError):
        def __init__(self, cat):
            self.category = cat
            super().__init__('fixture-secret')

    monkeypatch.setattr(capi_nas_smb, 'SMBError', FakeSMBError, raising=False)

    def fail(self):
        raise FakeSMBError(category)

    monkeypatch.setattr(capi_nas_smb.SMBClient, 'test_connection', fail)
    h = admin()
    token = get_token(h)
    h.headers.update({'Content-Type': 'application/json', 'X-CSRF-Token': token})
    status, payload, _ = run(h, 'POST', '/api/settings/nas/test')
    assert status == expected_status
    assert expected_keyword in payload['error']
    assert 'fixture-secret' not in str(payload)


@pytest.mark.parametrize('path', [
    '/api/settings/nas/run-now',
    '/api/settings/nas/retry-failed',
    '/api/settings/nas/recover',
])
def test_control_endpoints_require_admin_and_csrf(path, dependencies, monkeypatch):
    import capi_nas_worker

    called = []
    monkeypatch.setattr(capi_nas_worker, 'request_run_now', lambda p: called.append(('run_now', p)), raising=False)
    monkeypatch.setattr(capi_nas_worker, 'request_retry_failed', lambda p: called.append(('retry', p)), raising=False)
    monkeypatch.setattr(capi_nas_worker, 'request_clear_control_errors', lambda p: called.append(('clear', p)), raising=False)

    # Non-admin rejected
    h_non = Handler({'is_admin': False})
    assert run(h_non, 'POST', path)[0] == 403
    assert called == []

    # Admin without CSRF rejected
    h = admin()
    token = get_token(h)
    h.headers.update({'Content-Type': 'application/json'})
    assert run(h, 'POST', path)[0] == 403
    assert called == []

    # Admin with valid CSRF succeeds
    h.db.recover_nas_tracking = lambda: {'boundary_event_id': 5, 'cleared_dirty_scopes': 1}
    h.headers['X-CSRF-Token'] = token
    status, payload, _ = run(h, 'POST', path)
    assert status == 200
    assert payload['ok'] is True
    assert 'status' in payload


def test_template_contains_judgment_filter_backfill_dates_and_status_toolbar():
    rendered = (Path(__file__).resolve().parents[1] / 'templates' / '_nas_settings.html').read_text(encoding='utf-8')
    for token in (
        'name="judgment_filter"', 'value="ng_only"', 'value="custom"',
        'name="backfill_start_date"', 'name="backfill_end_date"',
        'id="nas-refresh"', 'id="nas-run-now"', 'id="nas-retry-failed"', 'id="nas-recover"',
        '上傳狀態概覽',
    ):
        assert token in rendered
