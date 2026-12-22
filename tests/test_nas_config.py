import json
import os
import sqlite3
import stat

import pytest


@pytest.mark.parametrize(
    'hostname,facility,server,share,base,domain,username',
    [
        ('mod1capi34', 'MOD1', '10.172.1.110', 'hwmod1fs$', 'CAPI/CAPI_AI', 'nbpb', 'lcm1user'),
        ('mod1aapi1', 'MOD1', '10.172.1.110', 'hwmod1fs$', 'AAPI/AAPI_AI', 'nbpb', 'lcm1user'),
        ('mod2capi1', 'MOD2', '10.174.1.103', 'hwmod2capi$', 'ALL/AI/CAPI', 'nbpd', 'lcm4adm'),
        ('mod2aapi1', 'MOD2', '10.174.1.103', 'hwmod2capi$', 'ALL/AI/AAPI', 'nbpd', 'lcm4adm'),
        ('mod1capi34', 'MOD2', '10.174.1.103', 'hwmod2capi$', 'ALL/AI/CAPI', 'nbpd', 'lcm4adm'),
    ],
)
def test_station_defaults_use_only_explicit_facility(hostname, facility, server, share, base, domain, username):
    from capi_nas_config import defaults
    result = defaults(hostname, facility)
    assert (result['server'], result['share'], result['base_path'], result['domain'], result['username']) == (server, share, base, domain, username)
    assert result['interval_minutes'] == 30
    assert result['enabled_types'] == {'overview': True, 'tile': True, 'side': True, 'within': True, 'edge': False}
    assert result['history'] is False
    assert result['password'] == ''
    assert result['enabled'] is True


@pytest.mark.parametrize('hostname,facility', [('unknown', 'MOD1'), ('capi-aapi', 'MOD1'), ('capi', 'unknown')])
def test_unknown_or_ambiguous_station_fails(hostname, facility):
    from capi_nas_config import defaults
    with pytest.raises(ValueError):
        defaults(hostname, facility)


def test_public_config_redacts_secret_without_mutating_input():
    from capi_nas_config import defaults, public_config
    config = defaults('capi', 'MOD1')
    config['password'] = 'fixture-only-not-real'
    result = public_config(config)
    assert 'fixture-only-not-real' not in repr(result)
    assert 'password' not in result
    assert result['password_configured'] is True
    assert result['enabled'] is True
    assert config['password'] == 'fixture-only-not-real'


def _db():
    conn = sqlite3.connect(':memory:')
    conn.executescript('''
        CREATE TABLE nas_config_head(singleton INTEGER PRIMARY KEY, active_generation TEXT, updated_at TEXT NOT NULL DEFAULT '');
        INSERT INTO nas_config_head(singleton) VALUES(1);
        CREATE TABLE nas_category_epochs(kind TEXT PRIMARY KEY, enabled INTEGER NOT NULL, enabled_from_event_id INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE nas_events(id INTEGER PRIMARY KEY);
    ''')
    return conn


def test_transactions_and_password_with_memory_store(monkeypatch):
    import contextlib
    import capi_nas_config as config

    store = {}
    monkeypatch.setattr(config, '_private_directory', lambda path: contextlib.nullcontext(None))
    monkeypatch.setattr(config, '_write_version', lambda directory, generation, value: store.__setitem__(generation, json.dumps(value)))
    monkeypatch.setattr(config, '_read_version', lambda directory, generation: json.loads(store[generation]))
    conn = _db()
    response = config.save_config('unused', conn, {'password': 'fixture-only-not-real'}, defaults=config.defaults('capi', 'MOD1'))
    assert 'fixture-only-not-real' not in repr(response)
    config.save_config('unused', conn, {'password': '', 'enabled_types': {'edge': True}})
    assert config.read_config('unused', conn)['password'] == 'fixture-only-not-real'
    assert 'fixture-only-not-real' not in repr(list(conn.iterdump()))
    conn.execute('INSERT INTO nas_events(id) VALUES(7)')
    conn.commit()
    config.save_config('unused', conn, {'enabled_types': {'edge': False}})
    config.save_config('unused', conn, {'enabled_types': {'edge': True}})
    assert conn.execute("SELECT enabled, enabled_from_event_id FROM nas_category_epochs WHERE kind='edge'").fetchone() == (1, 7)
    before = conn.execute('SELECT active_generation FROM nas_config_head').fetchone()
    conn.execute("CREATE TRIGGER reject_update BEFORE UPDATE ON nas_config_head BEGIN SELECT RAISE(ABORT, 'rejected'); END")
    conn.commit()
    with pytest.raises(sqlite3.DatabaseError):
        config.save_config('unused', conn, {'enabled_types': {'edge': False}})
    assert conn.execute('SELECT active_generation FROM nas_config_head').fetchone() == before
    assert conn.execute("SELECT enabled, enabled_from_event_id FROM nas_category_epochs WHERE kind='edge'").fetchone() == (1, 7)


def test_read_retries_when_old_generation_disappears(monkeypatch):
    import contextlib
    import capi_nas_config as config

    conn = _db()
    first, second = '1' * 32, '2' * 32
    conn.execute('UPDATE nas_config_head SET active_generation=?', (first,))
    conn.commit()
    monkeypatch.setattr(config, '_private_directory', lambda path: contextlib.nullcontext(None))

    def read_version(directory, generation):
        if generation == first:
            conn.execute('UPDATE nas_config_head SET active_generation=?', (second,))
            conn.commit()
            raise FileNotFoundError()
        return config.defaults('capi', 'MOD1')

    monkeypatch.setattr(config, '_read_version', read_version)
    assert config.read_config('unused', conn)['server'] == '10.172.1.110'


def test_first_password_save_registers_passwordless_defaults_first(monkeypatch):
    import contextlib
    import capi_nas_config as config

    store = {}
    writes = []
    monkeypatch.setattr(config, '_private_directory', lambda path: contextlib.nullcontext(None))
    def write_version(directory, generation, value):
        writes.append(value['password'])
        store[generation] = json.dumps(value)
    monkeypatch.setattr(config, '_write_version', write_version)
    monkeypatch.setattr(config, '_read_version', lambda directory, generation: json.loads(store[generation]))
    conn = _db()
    conn.execute('INSERT INTO nas_events(id) VALUES(5)')
    conn.commit()
    config.save_config('unused', conn, {'password': 'fixture-only-not-real'}, defaults=config.defaults('capi', 'MOD1'))
    assert writes == ['', 'fixture-only-not-real']
    assert config.read_config('unused', conn)['password'] == 'fixture-only-not-real'
    # Default-enabled kinds include post-install events before the first settings save.
    assert conn.execute("SELECT enabled_from_event_id FROM nas_category_epochs WHERE kind='overview'").fetchone() == (0,)


def test_concurrent_password_change_is_not_overwritten(monkeypatch):
    import contextlib
    import capi_nas_config as config

    store = {}
    conn = _db()
    monkeypatch.setattr(config, '_private_directory', lambda path: contextlib.nullcontext(None))
    monkeypatch.setattr(config, '_read_version', lambda directory, generation: json.loads(store[generation]))
    monkeypatch.setattr(config, '_write_version', lambda directory, generation, value: store.__setitem__(generation, json.dumps(value)))
    config.save_config('unused', conn, {'password': 'old-fixture'}, defaults=config.defaults('capi', 'MOD1'))
    changed = False
    def competing_write(directory, generation, value):
        nonlocal changed
        assert not conn.in_transaction
        store[generation] = json.dumps(value)
        if not changed:
            changed = True
            competitor = 'f' * 32
            new = dict(value, password='new-fixture')
            store[competitor] = json.dumps(new)
            conn.execute('UPDATE nas_config_head SET active_generation=?', (competitor,))
            conn.commit()
    monkeypatch.setattr(config, '_write_version', competing_write)
    config.save_config('unused', conn, {'password': '', 'interval_minutes': 45})
    final = config.read_config('unused', conn)
    assert final['password'] == 'new-fixture'
    assert final['interval_minutes'] == 45


def test_initial_defaults_do_not_skip_events_before_first_config(monkeypatch):
    import contextlib
    import capi_nas_config as config

    store = {}
    monkeypatch.setattr(config, '_private_directory', lambda path: contextlib.nullcontext(None))
    monkeypatch.setattr(config, '_write_version', lambda directory, generation, value: store.__setitem__(generation, json.dumps(value)))
    monkeypatch.setattr(config, '_read_version', lambda directory, generation: json.loads(store[generation]))
    conn = _db()
    conn.execute('INSERT INTO nas_events(id) VALUES(7)')
    conn.commit()
    config.save_config('unused', conn, {}, defaults=config.defaults('capi', 'MOD1'))
    rows = dict((kind, (enabled, boundary)) for kind, enabled, boundary in conn.execute(
        'SELECT kind, enabled, enabled_from_event_id FROM nas_category_epochs'))
    assert rows['overview'] == (1, 0)
    assert rows['tile'] == (1, 0)
    assert rows['side'] == (1, 0)
    assert rows['within'] == (1, 0)
    assert rows['edge'][0] == 0
    conn.execute('INSERT INTO nas_events(id) VALUES(9)')
    conn.commit()
    config.save_config('unused', conn, {'enabled_types': {'edge': True}})
    assert conn.execute("SELECT enabled, enabled_from_event_id FROM nas_category_epochs WHERE kind='edge'").fetchone() == (1, 9)


@pytest.mark.parametrize('patch', [
    {'enabled': 'yes'}, {'enabled': 1}, {'interval_minutes': 0}, {'interval_minutes': True},
    {'share': 'a/b'}, {'base_path': 'a;put x'}, {'username': 'bad\nname'},
    {'enabled_types': {'unknown': True}}, {'history': 'yes'},
])
def test_invalid_memory_patch_does_not_change_config(monkeypatch, patch, capsys):
    import contextlib
    import capi_nas_config as config

    store = {}
    monkeypatch.setattr(config, '_private_directory', lambda path: contextlib.nullcontext(None))
    monkeypatch.setattr(config, '_write_version', lambda directory, generation, value: store.__setitem__(generation, json.dumps(value)))
    monkeypatch.setattr(config, '_read_version', lambda directory, generation: json.loads(store[generation]))
    conn = _db()
    config.save_config('unused', conn, {'password': 'fixture-only-not-real'}, defaults=config.defaults('capi', 'MOD1'))
    before = conn.execute('SELECT active_generation FROM nas_config_head').fetchone()
    with pytest.raises(ValueError) as error:
        config.save_config('unused', conn, patch)
    assert 'fixture-only-not-real' not in str(error.value)
    assert 'fixture-only-not-real' not in repr(capsys.readouterr())
    assert conn.execute('SELECT active_generation FROM nas_config_head').fetchone() == before


def test_password_preserved_and_public_result_redacted(tmp_path):
    from capi_nas_config import defaults, save_config, read_config, public_config
    conn = _db()
    initial = defaults('capi', 'MOD1')
    save_config(tmp_path, conn, {'password': 'fixture-only-not-real'}, defaults=initial)
    response = save_config(tmp_path, conn, {'password': ''})
    assert 'fixture-only-not-real' not in repr(response)
    assert read_config(tmp_path, conn)['password'] == 'fixture-only-not-real'
    assert public_config(read_config(tmp_path, conn))['password_configured']
    assert 'fixture-only-not-real' not in repr(list(conn.iterdump()))


def test_category_reenable_starts_at_current_event_boundary(tmp_path):
    from capi_nas_config import defaults, save_config
    conn = _db()
    save_config(tmp_path, conn, {}, defaults=defaults('capi', 'MOD1'))
    conn.execute('INSERT INTO nas_events(id) VALUES(7)')
    conn.commit()
    save_config(tmp_path, conn, {'enabled_types': {'edge': True}})
    assert conn.execute("SELECT enabled, enabled_from_event_id FROM nas_category_epochs WHERE kind='edge'").fetchone() == (1, 7)
    save_config(tmp_path, conn, {'enabled_types': {'edge': False}})
    conn.execute('INSERT INTO nas_events(id) VALUES(9)')
    conn.commit()
    save_config(tmp_path, conn, {'enabled_types': {'edge': True}})
    assert conn.execute("SELECT enabled, enabled_from_event_id FROM nas_category_epochs WHERE kind='edge'").fetchone() == (1, 9)


@pytest.mark.parametrize('patch', [
    {'enabled': 'yes'}, {'enabled': 1}, {'interval_minutes': 0}, {'interval_minutes': True},
    {'share': 'a/b'}, {'base_path': 'a;put x'}, {'username': 'bad\nname'},
    {'enabled_types': {'unknown': True}}, {'history': 'yes'},
])
def test_invalid_patch_keeps_active_pointer(tmp_path, patch):
    from capi_nas_config import defaults, save_config
    conn = _db()
    save_config(tmp_path, conn, {}, defaults=defaults('capi', 'MOD1'))
    before = conn.execute('SELECT active_generation FROM nas_config_head').fetchone()
    with pytest.raises(ValueError):
        save_config(tmp_path, conn, patch)
    assert conn.execute('SELECT active_generation FROM nas_config_head').fetchone() == before


def test_legacy_version_missing_enabled_migrates_on_read_and_next_save(monkeypatch):
    import contextlib
    import capi_nas_config as config

    store = {}
    conn = _db()
    legacy_generation = '1' * 32
    legacy = config.defaults('capi', 'MOD1')
    legacy.pop('enabled', None)
    legacy['password'] = 'fixture-only-not-real'
    store[legacy_generation] = json.dumps(legacy)
    conn.execute('UPDATE nas_config_head SET active_generation=?', (legacy_generation,))
    conn.commit()
    monkeypatch.setattr(config, '_private_directory', lambda path: contextlib.nullcontext(None))
    monkeypatch.setattr(config, '_read_version', lambda directory, generation: json.loads(store[generation]))
    monkeypatch.setattr(config, '_write_version', lambda directory, generation, value: store.__setitem__(generation, json.dumps(value)))

    migrated = config.read_config('unused', conn)
    assert migrated['enabled'] is True
    assert migrated['password'] == 'fixture-only-not-real'

    response = config.save_config('unused', conn, {'interval_minutes': 45})
    saved = config.read_config('unused', conn)
    assert response['enabled'] is True
    assert saved['enabled'] is True
    assert saved['interval_minutes'] == 45
    assert saved['password'] == 'fixture-only-not-real'


@pytest.mark.parametrize('invalid_legacy', [
    {'enabled': 1},
    {'enabled': 'yes'},
    {'missing': 'share'},
])
def test_legacy_migration_rejects_invalid_or_other_incomplete_configs(monkeypatch, invalid_legacy):
    import contextlib
    import capi_nas_config as config

    generation = '1' * 32
    legacy = config.defaults('capi', 'MOD1')
    if invalid_legacy.get('missing'):
        legacy.pop(invalid_legacy['missing'])
        legacy.pop('enabled', None)
    else:
        legacy['enabled'] = invalid_legacy['enabled']
    conn = _db()
    conn.execute('UPDATE nas_config_head SET active_generation=?', (generation,))
    conn.commit()
    monkeypatch.setattr(config, '_private_directory', lambda path: contextlib.nullcontext(None))
    monkeypatch.setattr(config, '_read_version', lambda directory, requested: legacy)

    with pytest.raises(ValueError):
        config.read_config('unused', conn)


@pytest.mark.skipif(os.name != 'posix', reason='POSIX mode only')
def test_private_modes_and_reject_wide_directory(tmp_path):
    from capi_nas_config import defaults, save_config
    conn = _db()
    private = tmp_path / 'private'
    save_config(private, conn, {}, defaults=defaults('capi', 'MOD1'))
    assert stat.S_IMODE(private.stat().st_mode) == 0o700
    assert stat.S_IMODE(next(private.glob('config-*.json')).stat().st_mode) == 0o600
    wide = tmp_path / 'wide'
    wide.mkdir(mode=0o755)
    wide.chmod(0o755)
    with pytest.raises(PermissionError):
        save_config(wide, _db(), {}, defaults=defaults('capi', 'MOD1'))


def test_symlink_private_directory_is_rejected(tmp_path):
    from capi_nas_config import defaults, save_config
    target = tmp_path / 'target'
    target.mkdir(mode=0o700)
    link = tmp_path / 'link'
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip('Creating symbolic links is unavailable')
    with pytest.raises(ValueError):
        save_config(link, _db(), {}, defaults=defaults('capi', 'MOD1'))


def test_judgment_filter_and_backfill_dates_validate_and_migrate(monkeypatch):
    import contextlib
    import capi_nas_config as config

    store = {}
    conn = _db()
    monkeypatch.setattr(config, '_private_directory', lambda path: contextlib.nullcontext(None))
    monkeypatch.setattr(config, '_write_version', lambda directory, generation, value: store.__setitem__(generation, json.dumps(value)))
    monkeypatch.setattr(config, '_read_version', lambda directory, generation: json.loads(store[generation]))

    saved = config.save_config('unused', conn, {
        'judgment_filter': 'custom',
        'judgment_values': ['NG', 'OK-i', 'NG'],
        'backfill_start_date': '2026-12-01',
        'backfill_end_date': '2026-12-21',
    }, defaults=config.defaults('capi', 'MOD1'))
    assert saved['judgment_filter'] == 'custom'
    assert saved['judgment_values'] == ['NG', 'OK-i']
    assert saved['backfill_start_date'] == '2026-12-01'
    assert saved['backfill_end_date'] == '2026-12-21'

    for bad_patch in (
        {'judgment_filter': 'invalid'},
        {'judgment_filter': 'custom', 'judgment_values': []},
        {'judgment_values': ['BAD']},
        {'backfill_start_date': '2026/12/01'},
        {'backfill_start_date': '2026-12-22', 'backfill_end_date': '2026-12-21'},
    ):
        with pytest.raises(ValueError):
            config.save_config('unused', conn, bad_patch)

    # Legacy config lacking judgment_filter and backfill dates migrates cleanly.
    legacy_gen = 'a' * 32
    legacy_raw = config.defaults('capi', 'MOD1')
    for k in ('judgment_filter', 'judgment_values', 'backfill_start_date', 'backfill_end_date'):
        legacy_raw.pop(k, None)
    store[legacy_gen] = json.dumps(legacy_raw)
    conn.execute('UPDATE nas_config_head SET active_generation=?', (legacy_gen,))
    conn.commit()
    migrated = config.read_config('unused', conn)
    assert migrated['judgment_filter'] == 'all'
    assert migrated['judgment_values'] == []
    assert migrated['backfill_start_date'] == ''
    assert migrated['backfill_end_date'] == ''
