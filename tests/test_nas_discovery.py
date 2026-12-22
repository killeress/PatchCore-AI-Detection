from datetime import datetime
from pathlib import Path
import sqlite3
import json

import pytest

from capi_nas_discovery import (Candidate, advance_legacy_index, allocate_target,
                                discover, legacy_permit, legacy_still_valid,
                                production_day, resolve_within_url, _snapshot_paths)
import capi_nas_state as state


@pytest.mark.parametrize(('value', 'expected'), [
    ('2026-12-21 07:29:59', '20261220'),
    ('2026-12-21 07:30:00', '20261221'),
    ('2027-01-01 00:00:00', '20261231'),
])
def test_production_day_changes_at_0730(value, expected):
    assert production_day(datetime.fromisoformat(value)) == expected


@pytest.mark.parametrize('url', [
    '/heatmaps/../secret.png', '/heatmaps/%2e%2e/secret.png',
    'http://example.test/heatmaps/a.png', '/heatmaps/%2fetc/passwd',
    '/other/a.png', '/heatmaps/a.png?x=1', '/heatmaps/a.png#x',
    '/heatmaps/a%5cb.png', '/heatmaps/%00.png', '/heatmaps/C:/a.png',
    '/heatmaps/%252e%252e/a.png', '/heatmaps//a.png',
])
def test_within_url_rejects_escape_and_ambiguous_urls(url):
    with pytest.raises(ValueError):
        resolve_within_url(url, Path.cwd())


def test_within_url_maps_evidence_path():
    root = Path.cwd()
    assert resolve_within_url('/heatmaps/x/mask.png', root) == root / 'x' / 'mask.png'


@pytest.mark.parametrize('kind', ['overview', 'tile', 'edge', 'side'])
@pytest.mark.parametrize('absolute_root', [False, True])
@pytest.mark.parametrize('absolute_source', [False, True])
def test_snapshot_accepts_cwd_relative_and_absolute_paths(kind, absolute_root, absolute_source):
    root = Path('test_heatmaps')
    source = root / '20261221' / 'G' / 'a.jpg'
    snapshot = str(source.absolute() if absolute_source else source)
    if kind == 'side':
        snapshot = json.dumps({'artifacts': {'preview': snapshot}})
    errors = [0]
    found = _snapshot_paths(kind, snapshot, root.absolute() if absolute_root else root, errors)
    assert found == [Path.cwd() / 'test_heatmaps' / '20261221' / 'G' / 'a.jpg']
    assert errors == [0]


@pytest.mark.parametrize('source', [
    'other_heatmaps/20261221/G/a.jpg',
    'test_heatmaps/../secret.jpg',
    'test_heatmaps/../test_heatmaps/a.jpg',
    'https://example.test/heatmaps/a.jpg',
])
def test_snapshot_rejects_unsafe_relative_sources(source):
    errors = [0]
    assert _snapshot_paths('overview', source, 'test_heatmaps', errors) == []
    assert errors == [1]


@pytest.mark.parametrize('source', [
    'https://example.test/heatmaps/a.jpg',
    'test_heatmaps/a.jpg?download=1',
    'test_heatmaps/a.jpg#fragment',
])
def test_snapshot_rejects_urls_even_when_under_cwd_root(source):
    errors = [0]
    assert _snapshot_paths('overview', source, Path.cwd(), errors) == []
    assert errors == [1]


@pytest.mark.parametrize('source', [
    Path.cwd() / 'other_heatmaps' / 'a.jpg',
    Path.cwd() / 'test_heatmaps' / '..' / 'outside.jpg',
])
def test_snapshot_rejects_absolute_sources_outside_root(source):
    errors = [0]
    assert _snapshot_paths('overview', str(source), 'test_heatmaps', errors) == []
    assert errors == [1]


@pytest.mark.parametrize('absolute_source', [False, True])
def test_snapshot_rejects_symlink_component(monkeypatch, absolute_source):
    link = Path.cwd() / 'test_heatmaps' / 'link'
    original = Path.is_symlink
    monkeypatch.setattr(Path, 'is_symlink', lambda path: path == link or original(path))
    errors = [0]
    source = link / 'a.jpg' if absolute_source else Path('test_heatmaps/link/a.jpg')
    assert _snapshot_paths('overview', str(source), 'test_heatmaps', errors) == []
    assert errors == [1]


@pytest.mark.parametrize('alias', ['root_alias', 'parent_alias/heatmaps'])
@pytest.mark.parametrize('source_form', ['relative', 'absolute', 'resolved'])
def test_snapshot_accepts_configured_root_alias_but_not_inner_symlink(monkeypatch, alias, source_form):
    configured = Path.cwd() / alias
    resolved = Path.cwd() / 'actual_heatmaps'
    original_resolve = Path.resolve
    original_is_symlink = Path.is_symlink

    def fake_resolve(path, *args, **kwargs):
        if path == configured or path == Path(alias):
            return resolved
        return original_resolve(path, *args, **kwargs)

    def fake_is_symlink(path):
        return path == resolved / 'link' or original_is_symlink(path)

    monkeypatch.setattr(Path, 'resolve', fake_resolve)
    monkeypatch.setattr(Path, 'is_symlink', fake_is_symlink)
    source_root = {'relative': Path(alias), 'absolute': configured, 'resolved': resolved}[source_form]
    errors = [0]
    assert _snapshot_paths('overview', str(source_root / 'G' / 'a.jpg'), alias, errors) == [resolved / 'G' / 'a.jpg']
    assert errors == [0]
    assert _snapshot_paths('overview', str(source_root / 'link' / 'a.jpg'), alias, errors) == []
    assert _snapshot_paths('overview', str(source_root / '..' / 'outside.jpg'), alias, errors) == []
    assert errors == [2]


def candidate(record=1, event=1, kind='overview', source_id=1,
              path='C:/images/overview.png', time='2026-12-21 08:02:03',
              machine='M01', glass='PID', generation=0):
    return Candidate(event, record, generation, kind, source_id, Path(path),
                     datetime.fromisoformat(time), machine, glass)


def test_target_allocation_is_stable_and_separates_repeat_and_reinfer():
    db = sqlite3.connect(':memory:')
    original = candidate()
    assert allocate_target(db, original) == '20261221/M01/PID/overview.png'
    assert allocate_target(db, original) == '20261221/M01/PID/overview.png'
    assert allocate_target(db, candidate(event=2, generation=1)) == '20261221/M01/PID/overview_reinfer1.png'
    assert allocate_target(db, candidate(record=2, event=3, time='2026-12-21 08:03:04')) == '20261221/M01/PID_080304/overview.png'


def test_target_allocation_rejects_changed_record_identity():
    db = sqlite3.connect(':memory:')
    allocate_target(db, candidate())
    with pytest.raises(ValueError):
        allocate_target(db, candidate(event=2, source_id=2, path='C:/images/other.png', glass='OTHER'))
    with pytest.raises(ValueError):
        allocate_target(db, candidate(glass='OTHER'))


def test_target_allocation_remains_in_callers_transaction():
    db = sqlite3.connect(':memory:')
    allocate_target(db, candidate())
    assert db.in_transaction
    db.rollback()
    assert db.execute('SELECT COUNT(*) FROM nas_target_files').fetchone()[0] == 0


def test_duplicate_pid_at_same_second_is_not_silently_renamed():
    db = sqlite3.connect(':memory:')
    allocate_target(db, candidate())
    with pytest.raises(ValueError):
        allocate_target(db, candidate(record=2, event=2))


def test_windows_sanitization_and_case_insensitive_collision():
    db = sqlite3.connect(':memory:')
    assert allocate_target(db, candidate(machine='CON', glass='bad:name. ')) == '20261221/_CON/bad_name/overview.png'
    with pytest.raises(ValueError):
        allocate_target(db, candidate(record=2, event=2, machine='con', glass='bad?name'))


def test_distinct_sources_cannot_overwrite_and_within_regen_is_stable():
    db = sqlite3.connect(':memory:')
    allocate_target(db, candidate(path='C:/a/same.png'))
    with pytest.raises(ValueError):
        allocate_target(db, candidate(event=2, source_id=2, path='C:/b/SAME.png'))
    assert allocate_target(db, candidate(event=3, kind='within', source_id=10, path='C:/a/crop.png')) == '20261221/M01/PID/within_spec/crop.png'
    regenerated = candidate(event=4, kind='within', source_id=11, path='C:/a/crop.png')
    assert allocate_target(db, regenerated) == '20261221/M01/PID/within_spec/crop_regen11.png'
    assert allocate_target(db, regenerated) == '20261221/M01/PID/within_spec/crop_regen11.png'


def test_within_regeneration_in_new_source_directory_uses_log_id():
    db = sqlite3.connect(':memory:')
    first = candidate(event=1, kind='within', source_id=10, path='C:/old/crop.png')
    second = candidate(event=2, kind='within', source_id=11, path='C:/new/crop.png')
    assert allocate_target(db, first) == '20261221/M01/PID/within_spec/crop.png'
    assert allocate_target(db, second) == '20261221/M01/PID/within_spec/crop_regen11.png'


def test_side_white_uses_its_own_named_directory():
    db = sqlite3.connect(':memory:')
    assert allocate_target(db, candidate(kind='side', path='C:/images/side.jpg')) == '20261221/M01/PID/side_white/side.jpg'


def event_db():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY, request_time TEXT, machine_no TEXT, glass_id TEXT)')
    db.execute('CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE side_white_results(id INTEGER PRIMARY KEY, record_id INTEGER, payload TEXT)')
    db.execute('CREATE TABLE within_spec_review_log(id INTEGER PRIMARY KEY, inference_record_id INTEGER, source TEXT, detail_json TEXT)')
    state.initialize(db)
    db.execute("INSERT INTO inference_records VALUES (1,'2026-12-21 08:02:03','M01','PID')")
    db.executemany('INSERT INTO nas_category_epochs VALUES (?,1,0)',
                   [(kind,) for kind in ('overview', 'side', 'within')])
    db.commit()
    return db


def test_tracking_failure_prevents_all_discovery():
    db = event_db()
    db.execute('UPDATE nas_metadata SET tracking_failed=1')
    db.commit()
    with pytest.raises(RuntimeError):
        discover(db, heatmap_root=Path.cwd(), history=False, enabled={'overview'})


def test_event_snapshots_discover_only_owned_artifacts():
    db = event_db()
    root = Path.cwd()
    image = str(root / 'fake-image.png')
    side = str(root / 'fake-side.jpg')
    mask = str(root / 'fake-mask.png')
    db.execute('INSERT INTO image_results VALUES (1,1,?)', (image,))
    db.execute('INSERT INTO side_white_results VALUES (2,1,?)',
               (json.dumps({'artifacts': {'preview': side, 'other': str(root / 'notes.txt')}}),))
    db.execute('INSERT INTO within_spec_review_log VALUES (3,1,?,?)',
               ('inference', json.dumps({'visuals': [{'urls': {'mask': '/heatmaps/fake-mask.png'}}]})))
    state.begin_scope(db, str(root), 'op')
    for kind, source_id, path in [('overview', 1, image), ('side', 2, side), ('within', 3, mask)]:
        event = state.record_event(db, 1, 0, kind, source_id)
        state.record_artifact(db, event, str(root), 'op', path, heatmap_root=root)
    state.finish_scope(db, str(root), 'op')
    db.commit()
    result = discover(db, heatmap_root=root, history=False, enabled={'overview', 'side', 'within'})
    assert {(c.kind, c.record_id, c.source_path) for c in result} == {
        ('overview', 1, Path(image)), ('side', 1, Path(side)), ('within', 1, Path(mask))}


def test_discovery_reports_uncertain_current_owner_without_blocking_other_images():
    db = event_db()
    root = Path.cwd()
    affected, safe = str(root / 'affected.jpg'), str(root / 'safe.jpg')
    db.executemany('INSERT INTO image_results VALUES (?,?,?)', [(1, 1, affected), (2, 1, safe)])
    state.begin_scope(db, str(root), 'op')
    for source_id, path in [(1, affected), (2, safe)]:
        event = state.record_event(db, 1, 0, 'overview', source_id)
        state.record_artifact(db, event, str(root), 'op', path)
    state.finish_scope(db, str(root), 'op')
    db.execute('UPDATE nas_path_owner SET uncertain=1 WHERE path_key=?', (state._path_key(affected),))
    db.commit()
    result = discover(db, heatmap_root=root, history=False, enabled={'overview'})
    assert [item.source_path for item in result] == [Path(safe)]
    assert result.invalid_references == 1


def test_discovery_reports_current_owner_invalidated_by_recovery():
    db = event_db()
    root = Path.cwd()
    affected, safe = root / 'crashed' / 'a.jpg', root / 'safe' / 'b.jpg'
    db.executemany('INSERT INTO image_results VALUES (?,?,?)', [(1, 1, str(affected)), (2, 1, str(safe))])
    for source_id, path in [(1, affected), (2, safe)]:
        op = 'op-' + str(source_id)
        state.begin_scope(db, str(path.parent), op)
        event = state.record_event(db, 1, 0, 'overview', source_id)
        state.record_artifact(db, event, str(path.parent), op, str(path))
        state.finish_scope(db, str(path.parent), op)
    db.execute('INSERT INTO nas_recovered_scopes VALUES (?,?)', (str(affected.parent.resolve()), 2))
    db.commit()
    result = discover(db, heatmap_root=root, history=False, enabled={'overview'})
    assert [item.source_path for item in result] == [safe]
    assert result.invalid_references == 1


def test_discovery_reports_unowned_active_scope_without_blocking_other_images():
    db = event_db()
    db.execute('CREATE TABLE IF NOT EXISTS nas_scope_owners(op_id TEXT PRIMARY KEY, owner_token TEXT, file_device TEXT, file_inode TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS nas_owner_anomalies(op_id TEXT PRIMARY KEY)')
    root = Path.cwd()
    safe = root / 'safe' / 'image.jpg'
    db.execute('INSERT INTO image_results VALUES (1,1,?)', (str(safe),))
    state.begin_scope(db, str(safe.parent), 'valid')
    event = state.record_event(db, 1, 0, 'overview', 1)
    state.record_artifact(db, event, str(safe.parent), 'valid', str(safe))
    state.finish_scope(db, str(safe.parent), 'valid')
    state.begin_scope(db, str(root / 'other'), 'unowned')
    db.commit()
    result = discover(db, heatmap_root=root, history=False, enabled={'overview'})
    assert [item.source_path for item in result] == [safe]
    assert result.tracking_anomalies == 1
    db.execute('INSERT INTO nas_scope_owners VALUES (?,?,?,?)', ('unowned', None, '1', '1'))
    db.commit()
    assert discover(db, heatmap_root=root, history=False, enabled={'overview'}).tracking_anomalies == 1
    db.execute("UPDATE nas_scope_owners SET owner_token='' WHERE op_id='unowned'")
    db.commit()
    assert discover(db, heatmap_root=root, history=False, enabled={'overview'}).tracking_anomalies == 1
    db.execute("UPDATE nas_scope_owners SET owner_token='owner' WHERE op_id='unowned'")
    db.execute("INSERT INTO nas_owner_anomalies VALUES('unowned')")
    db.commit()
    assert discover(db, heatmap_root=root, history=False, enabled={'overview'}).tracking_anomalies == 1
    db.execute("DELETE FROM nas_owner_anomalies WHERE op_id='unowned'")
    db.commit()
    assert discover(db, heatmap_root=root, history=False, enabled={'overview'}).tracking_anomalies == 0
    db.execute("INSERT INTO nas_owner_cleanup_errors VALUES('owner-with-uncleaned-lock')")
    db.commit()
    assert discover(db, heatmap_root=root, history=False, enabled={'overview'}).tracking_anomalies == 1


def test_same_record_discovers_owned_relative_and_absolute_sources_beside_invalid():
    db = event_db()
    root = Path('test_heatmaps')
    relative = root / '20261221' / 'G' / 'a.jpg'
    absolute = Path.cwd() / root / '20261221' / 'G' / 'b.jpg'
    db.executemany('INSERT INTO image_results VALUES (?,?,?)', [
        (1, 1, str(relative)), (2, 1, str(absolute)),
        (3, 1, 'test_heatmaps/../outside.jpg')])
    state.begin_scope(db, str(root), 'op')
    for source_id, path in [(1, relative), (2, absolute)]:
        event = state.record_event(db, 1, 0, 'overview', source_id)
        state.record_artifact(db, event, str(root), 'op', str(path), heatmap_root=root)
    state.record_event(db, 1, 0, 'overview', 3)
    state.finish_scope(db, str(root), 'op')
    db.commit()
    found = discover(db, heatmap_root=root, history=False, enabled={'overview'})
    assert [(item.record_id, item.source_id, item.source_path) for item in found] == [
        (1, 1, Path.cwd() / relative), (1, 2, absolute)]
    assert found.invalid_references == 1


def test_category_epoch_excludes_events_at_or_before_reenable_boundary():
    db = event_db()
    root = Path.cwd()
    db.executemany('INSERT INTO image_results VALUES (?,?,?)', [
        (1, 1, str(root / 'old.png')), (2, 1, str(root / 'new.png'))])
    state.begin_scope(db, str(root), 'op')
    for source_id in (1, 2):
        event = state.record_event(db, 1, 0, 'overview', source_id)
        state.record_artifact(db, event, str(root), 'op', str(root / ('old.png' if source_id == 1 else 'new.png')))
    state.finish_scope(db, str(root), 'op')
    db.execute("UPDATE nas_category_epochs SET enabled_from_event_id=1 WHERE kind='overview'")
    db.commit()
    result = discover(db, heatmap_root=root, history=False, enabled={'overview'})
    assert [candidate.source_id for candidate in result] == [2]


def test_discovery_works_with_sqlite_row_factory():
    db = event_db()
    db.row_factory = sqlite3.Row
    assert discover(db, heatmap_root=Path.cwd(), history=False, enabled={'overview'}) == []


def test_within_empty_url_is_not_an_artifact_or_error():
    db = event_db()
    db.execute('INSERT INTO within_spec_review_log VALUES (1,1,?,?)',
               ('inference', json.dumps({'visuals': [{'urls': {'crop': '', 'mask': None}}]})))
    state.record_event(db, 1, 0, 'within', 1)
    db.commit()
    assert discover(db, heatmap_root=Path.cwd(), history=False, enabled={'within'}) == []


def test_invalid_within_url_does_not_hide_valid_sibling():
    db = event_db()
    root = Path.cwd()
    detail = {'visuals': [{'urls': {'bad': '/heatmaps/../secret.png', 'mask': '/heatmaps/mask.png'}}]}
    db.execute('INSERT INTO within_spec_review_log VALUES (1,1,?,?)', ('inference', json.dumps(detail)))
    state.begin_scope(db, str(root), 'op')
    event = state.record_event(db, 1, 0, 'within', 1)
    state.record_artifact(db, event, str(root), 'op', str(root / 'mask.png'), heatmap_root=root)
    state.finish_scope(db, str(root), 'op')
    db.commit()
    found = discover(db, heatmap_root=root, history=False, enabled={'within'})
    assert [item.source_path for item in found] == [root / 'mask.png']
    assert found.invalid_references == 1


def test_invalid_request_time_does_not_hide_next_valid_record():
    db = event_db()
    root = Path.cwd()
    db.execute("UPDATE inference_records SET request_time='bad' WHERE id=1")
    db.execute("INSERT INTO inference_records VALUES (2,'2026-12-21 08:02:04','M01','OTHER')")
    db.executemany('INSERT INTO image_results VALUES (?,?,?)', [(1, 1, str(root / 'bad.png')), (2, 2, str(root / 'good.png'))])
    state.begin_scope(db, str(root), 'op')
    for record_id, name in [(1, 'bad.png'), (2, 'good.png')]:
        event = state.record_event(db, record_id, 0, 'overview', record_id)
        state.record_artifact(db, event, str(root), 'op', str(root / name))
    state.finish_scope(db, str(root), 'op')
    db.commit()
    found = discover(db, heatmap_root=root, history=False, enabled={'overview'})
    assert [item.record_id for item in found] == [2]
    assert found.invalid_references == 1


def test_history_is_not_returned_without_legacy_index():
    db = event_db()
    assert discover(db, heatmap_root=Path.cwd(), history=True, enabled={'overview'}) == []


def test_legacy_index_paginates_and_replays_late_event():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY, request_time TEXT, machine_no TEXT, glass_id TEXT)')
    db.execute('CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE tile_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE edge_defect_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE side_white_results(id INTEGER PRIMARY KEY, record_id INTEGER, payload TEXT)')
    db.execute('CREATE TABLE within_spec_review_log(id INTEGER PRIMARY KEY, inference_record_id INTEGER, source TEXT, detail_json TEXT)')
    db.executemany("INSERT INTO inference_records VALUES (?, '2026-12-21 08:02:03', 'M01', 'PID')", [(1,), (2,)])
    path = str(Path.cwd() / 'same.png')
    db.executemany('INSERT INTO image_results VALUES (?,?,?)', [(1, 1, path), (2, 2, path)])
    state.initialize(db)
    db.commit()
    assert not advance_legacy_index(db, heatmap_root=Path.cwd(), page_size=1)
    late = str(Path.cwd() / 'late.jpg')
    db.execute('INSERT INTO side_white_results VALUES (3,1,?)',
               (json.dumps({'artifacts': {'preview': late}}),))
    state.record_event(db, 1, 0, 'side', 3)
    db.commit()
    for _ in range(30):
        if advance_legacy_index(db, heatmap_root=Path.cwd(), page_size=1):
            break
    else:
        pytest.fail('legacy scan did not finish')
    rows = db.execute('SELECT record_id,kind,path_key FROM nas_legacy_refs').fetchall()
    assert {(record, kind) for record, kind, value in rows if value.endswith('same.png')} == {(1, 'overview'), (2, 'overview')}
    assert any(record == 1 and kind == 'side' and value.endswith('late.jpg') for record, kind, value in rows)
    assert legacy_permit(db, candidate(event=None, path=path)) is None


def test_legacy_permit_requires_completed_index_and_no_later_writes():
    db = event_db()
    db.execute('CREATE TABLE tile_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE edge_defect_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    path = Path.cwd() / 'legacy.png'
    db.execute('UPDATE nas_metadata SET baseline_record_id=1')
    db.execute('INSERT INTO image_results VALUES (1,1,?)', (str(path),))
    db.commit()
    item = candidate(event=None, path=str(path))
    assert legacy_permit(db, item) is None
    for _ in range(30):
        if advance_legacy_index(db, heatmap_root=Path.cwd(), page_size=1):
            break
    else:
        pytest.fail('legacy scan did not finish')
    permit = legacy_permit(db, item)
    assert permit is not None
    assert legacy_still_valid(db, item, permit)
    assert [c.source_path for c in discover(db, heatmap_root=Path.cwd(), history=True, enabled={'overview'})] == [path]
    db.execute('INSERT INTO image_results VALUES (2,1,?)', (str(Path.cwd() / 'later.png'),))
    state.record_event(db, 1, 0, 'overview', 2)
    db.commit()
    assert legacy_permit(db, item) is None
    assert not legacy_still_valid(db, item, permit)
    for _ in range(10):
        if advance_legacy_index(db, heatmap_root=Path.cwd(), page_size=1):
            break
    else:
        pytest.fail('legacy replay did not catch up')
    permit = legacy_permit(db, item)
    assert permit is not None
    state.begin_scope(db, str(Path.cwd()), 'later')
    db.commit()
    assert legacy_permit(db, item) is None
    assert not legacy_still_valid(db, item, permit)
    state.record_write_intents(db, str(Path.cwd()), 'later', [{'path': str(path), 'succeeded': False}])
    state.finish_scope(db, str(Path.cwd()), 'later')
    db.commit()
    assert legacy_permit(db, item) is None


def test_legacy_permit_rejects_recovered_scope_but_not_sibling_scope():
    db = event_db()
    db.execute('CREATE TABLE tile_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE edge_defect_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE IF NOT EXISTS nas_recovered_scopes(scope TEXT PRIMARY KEY, finish_tick INTEGER NOT NULL)')
    root = Path.cwd()
    quarantined, safe = root / 'affected' / 'a.png', root / 'unaffected' / 'b.png'
    db.execute('UPDATE nas_metadata SET baseline_record_id=1')
    db.executemany('INSERT INTO image_results VALUES (?,?,?)', [(1, 1, str(quarantined)), (2, 1, str(safe))])
    db.commit()
    for _ in range(30):
        if advance_legacy_index(db, heatmap_root=root, page_size=2):
            break
    else:
        pytest.fail('legacy scan did not finish')
    before = candidate(event=None, source_id=1, path=str(quarantined))
    unrelated = candidate(event=None, source_id=2, path=str(safe))
    assert legacy_permit(db, before) is not None
    assert legacy_permit(db, unrelated) is not None
    db.execute('INSERT INTO nas_recovered_scopes VALUES (?,?)', (str(quarantined.parent.resolve()), 2))
    db.commit()
    assert legacy_permit(db, before) is None
    assert legacy_permit(db, unrelated) is not None
    found = discover(db, heatmap_root=root, history=True, enabled={'overview'})
    assert [item.source_path for item in found] == [safe]
    assert found.invalid_references == 1


def test_legacy_index_discovers_cwd_relative_source():
    db = event_db()
    db.execute('CREATE TABLE tile_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE edge_defect_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('UPDATE nas_metadata SET baseline_record_id=1')
    db.execute('INSERT INTO image_results VALUES (1,1,?)', ('test_heatmaps/20261221/G/a.jpg',))
    db.commit()
    for _ in range(30):
        if advance_legacy_index(db, heatmap_root='test_heatmaps', page_size=1):
            break
    else:
        pytest.fail('legacy scan did not finish')
    found = discover(db, heatmap_root='test_heatmaps', history=True, enabled={'overview'})
    assert [item.source_path for item in found] == [Path.cwd() / 'test_heatmaps' / '20261221' / 'G' / 'a.jpg']
    assert db.execute('SELECT invalid_count FROM nas_legacy_scan_errors').fetchone()[0] == 0


def test_legacy_index_accepts_source_under_configured_root_alias(monkeypatch):
    db = event_db()
    db.execute('CREATE TABLE tile_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE edge_defect_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('UPDATE nas_metadata SET baseline_record_id=1')
    db.execute('INSERT INTO image_results VALUES (1,1,?)', ('root_alias/G/a.jpg',))
    db.commit()
    configured = Path.cwd() / 'root_alias'
    resolved = Path.cwd() / 'actual_heatmaps'
    original_resolve = Path.resolve

    def fake_resolve(path, *args, **kwargs):
        if path == configured or path == Path('root_alias'):
            return resolved
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', fake_resolve)
    for _ in range(30):
        if advance_legacy_index(db, heatmap_root='root_alias', page_size=1):
            break
    else:
        pytest.fail('legacy scan did not finish')
    found = discover(db, heatmap_root='root_alias', history=True, enabled={'overview'})
    assert [item.source_path for item in found] == [resolved / 'G' / 'a.jpg']
    assert db.execute('SELECT invalid_count FROM nas_legacy_scan_errors').fetchone()[0] == 0


def test_legacy_permit_rejects_stale_transaction():
    db = event_db()
    db.execute('BEGIN')
    assert legacy_permit(db, candidate(event=None)) is None


def test_bad_historical_json_does_not_block_independently_indexed_picture():
    db = event_db()
    root = Path.cwd()
    db.execute('CREATE TABLE tile_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE edge_defect_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('UPDATE nas_metadata SET baseline_record_id=1')
    db.execute('INSERT INTO image_results VALUES (1,1,?)', (str(root / 'legacy.png'),))
    db.execute("INSERT INTO side_white_results VALUES (1,1,'{broken')")
    db.commit()
    for _ in range(30):
        if advance_legacy_index(db, heatmap_root=root, page_size=1):
            break
    else:
        pytest.fail('bad JSON prevented scan progress')
    assert db.execute('SELECT invalid_count FROM nas_legacy_scan_errors').fetchone()[0] == 1
    assert legacy_permit(db, candidate(event=None, path=str(root / 'legacy.png'))) is not None
    assert db.execute("SELECT COUNT(*) FROM nas_legacy_refs WHERE kind='side'").fetchone()[0] == 0


def test_discover_filters_by_judgment_and_backfill_production_date_range():
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE inference_records(id INTEGER PRIMARY KEY, request_time TEXT, machine_no TEXT, glass_id TEXT, ai_judgment TEXT)')
    db.execute('CREATE TABLE image_results(id INTEGER PRIMARY KEY, record_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE tile_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE edge_defect_results(id INTEGER PRIMARY KEY, image_result_id INTEGER, heatmap_path TEXT)')
    db.execute('CREATE TABLE side_white_results(id INTEGER PRIMARY KEY, record_id INTEGER, payload TEXT)')
    db.execute('CREATE TABLE within_spec_review_log(id INTEGER PRIMARY KEY, inference_record_id INTEGER, source TEXT, detail_json TEXT)')
    root = Path.cwd()
    # Record 1 & 2 are legacy (before initialize baseline):
    # Record 1 at 2026-12-19 02:00 -> factory production day 20261218
    # Record 2 at 2026-12-20 09:00 -> factory production day 20261220
    db.executemany('INSERT INTO inference_records VALUES (?,?,?,?,?)', [
        (1, '2026-12-19 02:00:00', 'M01', 'G1', 'NG'),
        (2, '2026-12-20 09:00:00', 'M01', 'G2', 'NG(edge)'),
    ])
    db.executemany('INSERT INTO image_results VALUES (?,?,?)', [
        (1, 1, str(root / 'old_day.jpg')),
        (2, 2, str(root / 'in_range.jpg')),
    ])
    state.initialize(db)
    db.executemany('INSERT INTO nas_category_epochs VALUES (?,1,0)', [('overview',)])
    # Records 3, 4, 5 are post-upgrade events with distinct judgments.
    db.executemany('INSERT INTO inference_records VALUES (?,?,?,?,?)', [
        (3, '2026-12-21 08:00:00', 'M01', 'G3', 'OK'),
        (4, '2026-12-21 08:01:00', 'M01', 'G4', 'OK-i'),
        (5, '2026-12-21 08:02:00', 'M01', 'G5', 'NG'),
    ])
    db.executemany('INSERT INTO image_results VALUES (?,?,?)', [
        (3, 3, str(root / 'ok.jpg')),
        (4, 4, str(root / 'oki.jpg')),
        (5, 5, str(root / 'ng.jpg')),
    ])
    state.begin_scope(db, str(root), 'op-post')
    for rec_id, name in [(3, 'ok.jpg'), (4, 'oki.jpg'), (5, 'ng.jpg')]:
        ev = state.record_event(db, rec_id, 0, 'overview', rec_id)
        state.record_artifact(db, ev, str(root), 'op-post', str(root / name))
    state.finish_scope(db, str(root), 'op-post')
    db.commit()

    for _ in range(30):
        if advance_legacy_index(db, heatmap_root=root, page_size=5):
            break

    ng_only = discover(db, heatmap_root=root, history=False, enabled={'overview'}, judgment_filter='ng_only')
    assert [c.record_id for c in ng_only] == [5]

    custom = discover(db, heatmap_root=root, history=False, enabled={'overview'},
                      judgment_filter='custom', judgment_values=['OK-i', 'NG'])
    assert [c.record_id for c in custom] == [4, 5]

    ranged = discover(db, heatmap_root=root, history=True, enabled={'overview'},
                      backfill_start_date='2026-12-20', backfill_end_date='2026-12-20')
    assert [c.record_id for c in ranged if c.event_id is None] == [2]
