"""Discover and name inference artifacts for NAS archival."""

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import sqlite3
import unicodedata
from urllib.parse import unquote, urlsplit


def production_day(request_time):
    """Return the production date, whose boundary is 07:30 local time."""
    return (request_time - timedelta(hours=7, minutes=30)).strftime('%Y%m%d')


def resolve_within_url(url, heatmap_root):
    """Resolve one local evidence URL without following path symlinks."""
    try:
        parts = urlsplit(url)
        if (parts.scheme or parts.netloc or parts.query or parts.fragment or
                not parts.path.startswith('/heatmaps/')):
            raise ValueError('Not a local heatmap URL')
        relative = unquote(parts.path[len('/heatmaps/'):], errors='strict')
        components = relative.split('/')
        if any(not item or item in ('.', '..') or
               any(ord(ch) < 32 or ch in '\\:*?"<>|%' for ch in item)
               for item in components):
            raise ValueError('Unsafe heatmap path')
        root = Path(heatmap_root).resolve()
        result = root
        for component in components:
            result = result / component
            if result.is_symlink():
                raise ValueError('Heatmap symlink is not allowed')
        if not result.resolve().is_relative_to(root):
            raise ValueError('Heatmap path escapes root')
        return result
    except (TypeError, UnicodeError) as exc:
        raise ValueError('Invalid heatmap URL') from exc


@dataclass(frozen=True)
class Candidate:
    event_id: int | None
    record_id: int
    generation: int
    kind: str
    source_id: int
    source_path: Path
    request_time: datetime
    machine_no: str
    glass_id: str
    ai_judgment: str = ''


def matches_judgment_filter(ai_judgment, judgment_filter='all', judgment_values=()):
    """Match an inference record's ai_judgment against the configured filter."""
    mode = judgment_filter or 'all'
    if mode == 'all':
        return True
    val = str(ai_judgment or '').strip()

    def matches_token(token):
        if token == 'NG':
            return val == 'NG' or val.startswith('NG')
        if token in ('OK', 'OK-i', 'OK-s'):
            return val == token
        if token == 'ERR':
            return val.startswith('ERR')
        return False

    if mode == 'ng_only':
        return matches_token('NG')
    if mode == 'custom':
        return any(matches_token(token) for token in (judgment_values or ()))
    raise ValueError('Invalid NAS judgment filter')


def in_backfill_date_range(request_time, start_date='', end_date=''):
    """Check whether request_time's factory production day falls in [start_date, end_date]."""
    if not start_date and not end_date:
        return True
    if request_time is None:
        return False
    day = production_day(request_time)
    if start_date and day < str(start_date).replace('-', ''):
        return False
    if end_date and day > str(end_date).replace('-', ''):
        return False
    return True


def _windows_component(value):
    value = re.sub(r'[\x00-\x1f<>:"/\\|?*]', '_', str(value)).rstrip(' .')
    if not value:
        value = '_'
    if re.fullmatch(r'(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])', value.split('.')[0]):
        value = '_' + value
    return value


def _fold(value):
    return unicodedata.normalize('NFKC', value).casefold()


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _local_source(value, root):
    path = Path(value)
    if not path.is_absolute():
        parts = urlsplit(value)
        if path.anchor or parts.scheme or parts.netloc or parts.query or parts.fragment:
            raise ValueError('Artifact path must be a local path')
        # HeatmapManager writes relative paths against the process working directory.
        path = Path.cwd() / path
    configured_root = Path(os.path.abspath(root))
    root = Path(root).resolve()
    try:
        relative = path.relative_to(configured_root)
    except ValueError:
        try:
            relative = path.relative_to(root)
        except ValueError as exc:
            raise ValueError('Artifact path is outside heatmap root') from exc
    current = root
    for component in relative.parts:
        if component in ('.', '..'):
            raise ValueError('Unsafe artifact path')
        current = current / component
        if current.is_symlink():
            raise ValueError('Artifact symlink is not allowed')
    if not current.resolve().is_relative_to(root):
        raise ValueError('Artifact path escapes heatmap root')
    return current


def _snapshot_paths(kind, snapshot, root, errors):
    if not snapshot:
        return []
    if kind in {'overview', 'tile', 'edge'}:
        try:
            return [_local_source(snapshot, root)]
        except (ValueError, OSError):
            errors[0] = min(2147483647, errors[0] + 1)
            return []
    try:
        data = json.loads(snapshot)
        if not isinstance(data, dict):
            raise ValueError('Invalid artifact snapshot')
    except (ValueError, TypeError):
        errors[0] = min(2147483647, errors[0] + 1)
        return []
    if kind == 'side':
        paths = []
        for value in _strings(data.get('artifacts', {})):
            if Path(value).suffix.lower() in {'.jpg', '.jpeg'}:
                try:
                    paths.append(_local_source(value, root))
                except (ValueError, OSError):
                    errors[0] = min(2147483647, errors[0] + 1)
        return paths
    if kind == 'within':
        paths = []
        visuals = data.get('visuals') or []
        if not isinstance(visuals, list):
            errors[0] = min(2147483647, errors[0] + 1)
            return []
        for visual in visuals:
            if isinstance(visual, dict):
                for url in _strings(visual.get('urls', {})):
                    if url:
                        try:
                            paths.append(resolve_within_url(url, root))
                        except (ValueError, OSError):
                            errors[0] = min(2147483647, errors[0] + 1)
        return paths
    errors[0] = min(2147483647, errors[0] + 1)
    return []


_LEGACY_QUERIES = {
    'overview': '''SELECT id,record_id,heatmap_path FROM image_results
        WHERE id>? AND id<=? AND record_id<=? ORDER BY id LIMIT ?''',
    'tile': '''SELECT t.id,i.record_id,t.heatmap_path FROM tile_results t
        JOIN image_results i ON i.id=t.image_result_id
        WHERE t.id>? AND t.id<=? AND i.record_id<=? ORDER BY t.id LIMIT ?''',
    'edge': '''SELECT t.id,i.record_id,t.heatmap_path FROM edge_defect_results t
        JOIN image_results i ON i.id=t.image_result_id
        WHERE t.id>? AND t.id<=? AND i.record_id<=? ORDER BY t.id LIMIT ?''',
    'side': '''SELECT id,record_id,payload FROM side_white_results
        WHERE id>? AND id<=? AND record_id<=? ORDER BY id LIMIT ?''',
    'within': '''SELECT id,inference_record_id,detail_json FROM within_spec_review_log
        WHERE id>? AND id<=? AND inference_record_id<=? AND source='inference'
        ORDER BY id LIMIT ?''',
}
_LEGACY_TABLES = {'overview': 'image_results', 'tile': 'tile_results',
                  'edge': 'edge_defect_results', 'side': 'side_white_results',
                  'within': 'within_spec_review_log'}


def advance_legacy_index(conn, *, heatmap_root, page_size=100):
    """Advance one bounded legacy page; commits its own short transactions.

    The index is conservative and includes replayed event snapshots.  It is
    not by itself permission to upload: owners, later write intents and the
    current tracker state must still be checked immediately before use.
    """
    if conn.in_transaction:
        raise RuntimeError('Legacy indexing requires a fresh connection')
    if not isinstance(page_size, int) or not 1 <= page_size <= 100:
        raise ValueError('page_size must be between 1 and 100')
    root = str(Path(heatmap_root).resolve())
    try:
        conn.execute('BEGIN IMMEDIATE')
        meta = conn.execute('SELECT baseline_record_id,tracking_failed FROM nas_metadata WHERE singleton=1').fetchone()
        if not meta or meta[1] != 0:
            raise RuntimeError('NAS tracking unavailable or failed')
        conn.execute('''CREATE TABLE IF NOT EXISTS nas_legacy_scan (
            singleton INTEGER PRIMARY KEY CHECK(singleton=1), root TEXT NOT NULL,
            baseline INTEGER NOT NULL, stage INTEGER NOT NULL, cursor INTEGER NOT NULL,
            end_id INTEGER NOT NULL, start_event_id INTEGER NOT NULL)''')
        conn.execute('''CREATE TABLE IF NOT EXISTS nas_legacy_scan_limits (
            kind TEXT PRIMARY KEY, max_id INTEGER NOT NULL)''')
        conn.execute('''CREATE TABLE IF NOT EXISTS nas_legacy_scan_errors (
            singleton INTEGER PRIMARY KEY CHECK(singleton=1), invalid_count INTEGER NOT NULL)''')
        conn.execute('INSERT OR IGNORE INTO nas_legacy_scan_errors VALUES (1,0)')
        conn.execute('''CREATE TABLE IF NOT EXISTS nas_legacy_refs (
            record_id INTEGER NOT NULL, kind TEXT NOT NULL, source_id INTEGER NOT NULL,
            path_key TEXT NOT NULL, legacy INTEGER NOT NULL,
            PRIMARY KEY(record_id,kind,source_id,path_key))''')
        conn.execute('CREATE INDEX IF NOT EXISTS nas_legacy_refs_path ON nas_legacy_refs(path_key)')
        scan = conn.execute('SELECT root,baseline,stage,cursor,end_id,start_event_id FROM nas_legacy_scan WHERE singleton=1').fetchone()
        if scan is None:
            for kind, table in _LEGACY_TABLES.items():
                high = conn.execute(f'SELECT COALESCE(MAX(id),0) FROM {table}').fetchone()[0]
                conn.execute('INSERT INTO nas_legacy_scan_limits VALUES (?,?)', (kind, high))
            event_high = conn.execute('SELECT COALESCE(MAX(id),0) FROM nas_events').fetchone()[0]
            first_high = conn.execute('SELECT max_id FROM nas_legacy_scan_limits WHERE kind=?', ('overview',)).fetchone()[0]
            conn.execute('INSERT INTO nas_legacy_scan VALUES (1,?,?,?,?,?,?)', (root, meta[0], 0, 0, first_high, event_high))
            scan = (root, meta[0], 0, 0, first_high, event_high)
        if scan[0] != root or scan[1] != meta[0]:
            raise RuntimeError('Legacy index root or baseline changed')
        conn.commit()
        stage, cursor, end_id = scan[2:5]
        kinds = list(_LEGACY_QUERIES)
        if stage < len(kinds):
            kind = kinds[stage]
            raw = conn.execute(_LEGACY_QUERIES[kind], (cursor, end_id, scan[1], page_size)).fetchall()
            entries = [(record, kind, source, snapshot) for source, record, snapshot in raw]
        else:
            raw = conn.execute('''SELECT id,record_id,kind,source_id,source_snapshot FROM nas_events
                WHERE id>? AND id<=? ORDER BY id LIMIT ?''', (cursor, end_id, page_size)).fetchall()
            entries = [(record, kind, source, snapshot) for _, record, kind, source, snapshot in raw]
        references = []
        errors = [0]
        for record, kind, source, snapshot in entries:
            for path in _snapshot_paths(kind, snapshot, heatmap_root, errors):
                references.append((record, kind, source, os.path.normcase(str(path.resolve())), int(stage < len(kinds))))
        conn.execute('BEGIN IMMEDIATE')
        current = conn.execute('SELECT stage,cursor,end_id FROM nas_legacy_scan WHERE singleton=1').fetchone()
        meta = conn.execute('SELECT baseline_record_id,tracking_failed FROM nas_metadata WHERE singleton=1').fetchone()
        if tuple(current) != (stage, cursor, end_id) or not meta or meta[1] != 0:
            raise RuntimeError('Legacy index or tracking changed while scanning')
        conn.executemany('''INSERT INTO nas_legacy_refs VALUES (?,?,?,?,?)
            ON CONFLICT(record_id,kind,source_id,path_key) DO UPDATE SET legacy=MAX(legacy,excluded.legacy)''', references)
        if errors[0]:
            conn.execute('UPDATE nas_legacy_scan_errors SET invalid_count=MIN(2147483647,invalid_count+?) WHERE singleton=1', (errors[0],))
        if raw:
            conn.execute('UPDATE nas_legacy_scan SET cursor=? WHERE singleton=1', (raw[-1][0],))
            done = False
        elif stage < len(kinds):
            stage += 1
            high = (conn.execute('SELECT max_id FROM nas_legacy_scan_limits WHERE kind=?', (kinds[stage],)).fetchone()[0]
                    if stage < len(kinds) else conn.execute('SELECT COALESCE(MAX(id),0) FROM nas_events').fetchone()[0])
            conn.execute('UPDATE nas_legacy_scan SET stage=?,cursor=0,end_id=? WHERE singleton=1', (stage, high))
            done = False
        else:
            latest = conn.execute('SELECT COALESCE(MAX(id),0) FROM nas_events').fetchone()[0]
            if latest > end_id:
                conn.execute('UPDATE nas_legacy_scan SET end_id=? WHERE singleton=1', (latest,))
                done = False
            else:
                conn.execute('UPDATE nas_legacy_scan SET cursor=end_id WHERE singleton=1')
                done = True
        conn.commit()
        return done
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise


@dataclass(frozen=True)
class LegacyPermit:
    record_id: int
    kind: str
    source_id: int
    path_key: str
    event_head: int
    scopes: tuple


def legacy_permit(conn, candidate):
    """Issue best-effort legacy permission from one fresh SQLite snapshot."""
    if conn.in_transaction or candidate.event_id is not None or candidate.generation != 0:
        return None
    path = Path(candidate.source_path)
    if not path.is_absolute():
        return None
    if any(part.is_symlink() for part in (path, *path.parents)):
        return None
    key = os.path.normcase(str(path.resolve()))
    try:
        rows = conn.execute('''SELECT
          (SELECT tracking_failed FROM nas_metadata WHERE singleton=1),
          (SELECT stage FROM nas_legacy_scan WHERE singleton=1),
          (SELECT cursor FROM nas_legacy_scan WHERE singleton=1),
          (SELECT end_id FROM nas_legacy_scan WHERE singleton=1),
          (SELECT COALESCE(MAX(id),0) FROM nas_events),
          (SELECT COUNT(DISTINCT record_id) FROM nas_legacy_refs WHERE path_key=?),
          EXISTS(SELECT 1 FROM nas_legacy_refs WHERE path_key=? AND record_id=? AND kind=? AND source_id=? AND legacy=1),
          EXISTS(SELECT 1 FROM nas_path_owner WHERE path_key=?),
          EXISTS(SELECT 1 FROM nas_operation_writes WHERE path_key=?),
          (SELECT request_time FROM inference_records WHERE id=?),
          (SELECT machine_no FROM inference_records WHERE id=?),
          (SELECT glass_id FROM inference_records WHERE id=?),
            s.scope,s.epoch,s.dirty,
            EXISTS(SELECT 1 FROM nas_scope_operations o WHERE o.scope=s.scope AND o.active=1),
            s.recovered
          FROM (SELECT NULL AS scope,NULL AS epoch,NULL AS dirty,0 AS recovered
                UNION ALL SELECT scope,epoch,dirty,0 FROM nas_scopes
                UNION ALL SELECT scope,NULL,0,1 FROM nas_recovered_scopes) s''',
          (key, key, candidate.record_id, candidate.kind, candidate.source_id,
           key, key, candidate.record_id, candidate.record_id, candidate.record_id)).fetchall()
        base = rows[0]
        if (base[0] != 0 or base[1] != len(_LEGACY_QUERIES) or base[2] is None or
                base[2] < base[3] or base[3] < base[4] or base[5] != 1 or
                not base[6] or base[7] or base[8] or not base[9] or
                 datetime.fromisoformat(base[9]) != candidate.request_time or
                 base[10] != candidate.machine_no or base[11] != candidate.glass_id):
            return None
        scopes = []
        for row in rows:
            if row[12] is None:
                continue
            scope = os.path.normcase(str(Path(row[12]).resolve()))
            if Path(key).is_relative_to(Path(scope)):
                if row[14] or row[15] or row[16]:
                    return None
                scopes.append((scope, row[13]))
        return LegacyPermit(candidate.record_id, candidate.kind, candidate.source_id,
                            key, base[4], tuple(sorted(scopes)))
    except (sqlite3.Error, ValueError, OSError):
        return None


def legacy_still_valid(conn, candidate, permit):
    return isinstance(permit, LegacyPermit) and legacy_permit(conn, candidate) == permit


class DiscoveryResult(list):
    """List-compatible results with a bounded, path-free invalid item count."""
    def __init__(self, values, invalid_references, tracking_anomalies=0):
        super().__init__(values)
        self.invalid_references = min(invalid_references, 2147483647)
        self.tracking_anomalies = min(tracking_anomalies, 2147483647)


def discover(conn, *, heatmap_root, history, enabled,
             judgment_filter='all', judgment_values=(),
             backfill_start_date='', backfill_end_date=''):
    """Return permitted events and, when ready, permitted legacy artifacts."""
    from capi_nas_state import recovered_path, snapshot_permit

    if conn.in_transaction:
        raise RuntimeError('Discovery requires a fresh autocommit read connection')
    try:
        metadata = conn.execute('SELECT tracking_failed FROM nas_metadata WHERE singleton=1').fetchone()
        if not metadata or metadata[0] != 0:
            raise RuntimeError('NAS tracking unavailable or failed')
        tracking_anomalies = conn.execute('''SELECT count(*) FROM nas_scope_operations o
            LEFT JOIN nas_scope_owners owner ON owner.op_id=o.op_id
            LEFT JOIN nas_owner_anomalies anomaly ON anomaly.op_id=o.op_id
            WHERE o.active=1 AND (owner.op_id IS NULL OR COALESCE(owner.owner_token,'')=''
                OR COALESCE(owner.file_device,'')='' OR COALESCE(owner.file_inode,'')=''
                OR anomaly.op_id IS NOT NULL)''').fetchone()[0]
        tracking_anomalies += conn.execute('SELECT count(*) FROM nas_owner_cleanup_errors').fetchone()[0]
        epochs = [tuple(row) for row in conn.execute('SELECT kind,enabled,enabled_from_event_id FROM nas_category_epochs ORDER BY kind')]
        by_kind = {kind: (on, boundary) for kind, on, boundary in epochs}
        if any(kind not in by_kind or not by_kind[kind][0] for kind in enabled):
            raise RuntimeError('NAS category configuration is inconsistent')
        head_row = conn.execute('SELECT active_generation FROM nas_config_head WHERE singleton=1').fetchone()
        if not head_row:
            raise RuntimeError('NAS configuration pointer is missing')
        head = head_row[0]
        event_head = conn.execute('SELECT COALESCE(MAX(id),0) FROM nas_events').fetchone()[0]
        has_judgment = any(
            row[1] == 'ai_judgment'
            for row in conn.execute('PRAGMA table_info(inference_records)').fetchall()
        )
        judgment_expr = 'r.ai_judgment' if has_judgment else "''"
        candidates = []
        errors = [0]
        last_time, last_record, last_event = '', 0, 0
        while True:
            rows = conn.execute(f'''SELECT e.id,e.record_id,e.generation,e.kind,e.source_id,e.source_snapshot,
                r.request_time,r.machine_no,r.glass_id,{judgment_expr} FROM nas_events e
                JOIN inference_records r ON r.id=e.record_id
                WHERE e.id<=? AND (r.request_time,r.id,e.id) > (?,?,?)
                ORDER BY r.request_time,r.id,e.id LIMIT 100''',
                (event_head, last_time, last_record, last_event)).fetchall()
            if not rows:
                break
            for event_id, record_id, generation, kind, source_id, snapshot, request_time, machine, glass, ai_judgment in rows:
                if kind not in enabled or event_id <= by_kind[kind][1]:
                    continue
                if not matches_judgment_filter(ai_judgment, judgment_filter, judgment_values):
                    continue
                try:
                    timestamp = datetime.fromisoformat(request_time)
                except (ValueError, TypeError):
                    errors[0] = min(2147483647, errors[0] + 1)
                    continue
                for path in dict.fromkeys(_snapshot_paths(kind, snapshot, heatmap_root, errors)):
                    if snapshot_permit(conn, event_id, str(path)) is not None:
                        candidates.append(Candidate(event_id, record_id, generation, kind, source_id,
                                                    path, timestamp, machine, glass, ai_judgment or ''))
                    elif conn.execute('''SELECT 1 FROM nas_event_paths e
                        JOIN nas_path_owner p ON p.path_key=e.path_key AND p.op_id=e.op_id
                        WHERE e.event_id=? AND e.path_key=? AND p.uncertain=1''',
                        (event_id, os.path.normcase(str(path.resolve())))).fetchone() or recovered_path(conn, event_id, str(path)):
                        # Do not silently drop a current image quarantined after a crash.
                        # Superseded events have a different owner and are not errors.
                        errors[0] = min(2147483647, errors[0] + 1)
            last_time, last_record, last_event = rows[-1][6], rows[-1][1], rows[-1][0]
        if history and conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='nas_legacy_refs'").fetchone():
            recovered_scopes = tuple(Path(row[0]).resolve() for row in conn.execute(
                'SELECT scope FROM nas_recovered_scopes'))
            last_key = (0, '', 0, '')
            while True:
                refs = conn.execute(f'''SELECT l.record_id,l.kind,l.source_id,l.path_key,
                    r.request_time,r.machine_no,r.glass_id,{judgment_expr} FROM nas_legacy_refs l
                    JOIN inference_records r ON r.id=l.record_id WHERE l.legacy=1
                    AND (l.record_id,l.kind,l.source_id,l.path_key) > (?,?,?,?)
                    ORDER BY l.record_id,l.kind,l.source_id,l.path_key LIMIT 100''', last_key).fetchall()
                if not refs:
                    break
                for record_id, kind, source_id, path_key, request_time, machine, glass, ai_judgment in refs:
                    if kind not in enabled or kind == 'edge' or by_kind[kind][1] != 0:
                        continue
                    if not matches_judgment_filter(ai_judgment, judgment_filter, judgment_values):
                        continue
                    try:
                        timestamp = datetime.fromisoformat(request_time)
                        if not in_backfill_date_range(timestamp, backfill_start_date, backfill_end_date):
                            continue
                        path = _local_source(path_key, heatmap_root)
                        item = Candidate(None, record_id, 0, kind, source_id, path,
                                         timestamp, machine, glass, ai_judgment or '')
                    except (ValueError, TypeError, OSError):
                        errors[0] = min(2147483647, errors[0] + 1)
                        continue
                    if legacy_permit(conn, item) is not None:
                        candidates.append(item)
                    elif any(path.is_relative_to(scope) for scope in recovered_scopes):
                        # The crashed producer may have changed any old file in
                        # this scope. Report those historical images explicitly.
                        errors[0] = min(2147483647, errors[0] + 1)
                last_key = tuple(refs[-1][:4])
        final_meta = conn.execute('SELECT tracking_failed FROM nas_metadata WHERE singleton=1').fetchone()
        final_head = conn.execute('SELECT active_generation FROM nas_config_head WHERE singleton=1').fetchone()
        if (not final_meta or final_meta[0] != 0 or
                [tuple(row) for row in conn.execute('SELECT kind,enabled,enabled_from_event_id FROM nas_category_epochs ORDER BY kind')] != epochs or
                not final_head or final_head[0] != head):
            raise RuntimeError('NAS tracking or configuration changed during discovery')
        return DiscoveryResult(sorted(candidates, key=lambda item: (item.request_time, item.record_id, item.event_id or 0,
                                                     item.kind, item.source_id, str(item.source_path))), errors[0], tracking_anomalies)
    except sqlite3.Error as exc:
        raise RuntimeError('Cannot read NAS tracking state') from exc


def allocate_target(conn, candidate):
    """Reserve a stable relative target in the caller's transaction."""
    if candidate.kind not in {'overview', 'tile', 'edge', 'side', 'within'}:
        raise ValueError('Unknown artifact type')
    if candidate.generation < 0:
        raise ValueError('Invalid generation')
    conn.execute('''CREATE TABLE IF NOT EXISTS nas_target_records (
        record_id INTEGER PRIMARY KEY, day TEXT NOT NULL, machine TEXT NOT NULL,
        machine_raw TEXT NOT NULL, glass_raw TEXT NOT NULL, requested_at TEXT NOT NULL,
        directory TEXT NOT NULL, directory_key TEXT NOT NULL UNIQUE)''')
    conn.execute('''CREATE TABLE IF NOT EXISTS nas_target_files (
        identity TEXT PRIMARY KEY, target TEXT NOT NULL, target_key TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL, source_path TEXT NOT NULL, record_id INTEGER NOT NULL,
        generation INTEGER NOT NULL, source_id INTEGER NOT NULL)''')
    path = str(candidate.source_path)
    identity = f'{candidate.record_id}:{candidate.kind}:{candidate.source_id}:{candidate.event_id}:{path}'
    existing = conn.execute('SELECT target FROM nas_target_files WHERE identity=?', (identity,)).fetchone()
    if existing:
        record = conn.execute('SELECT machine_raw,glass_raw,requested_at FROM nas_target_records WHERE record_id=?',
                              (candidate.record_id,)).fetchone()
        if (not record or (record[0], record[1], datetime.fromisoformat(record[2])) !=
                (candidate.machine_no, candidate.glass_id, candidate.request_time)):
            raise ValueError('Record identity changed')
        return existing[0]
    if not conn.in_transaction:
        conn.execute('BEGIN')
    conn.execute('SAVEPOINT nas_allocate_target')
    try:
        record = conn.execute('SELECT directory,machine_raw,glass_raw,requested_at FROM nas_target_records WHERE record_id=?',
                              (candidate.record_id,)).fetchone()
        if record:
            if (record[1], record[2], datetime.fromisoformat(record[3])) != (
                    candidate.machine_no, candidate.glass_id, candidate.request_time):
                raise ValueError('Record identity changed')
            directory = record[0]
        else:
            day = production_day(candidate.request_time)
            machine = _windows_component(candidate.machine_no)
            glass = _windows_component(candidate.glass_id)
            existing_records = conn.execute('''SELECT machine_raw,glass_raw,requested_at,directory
                FROM nas_target_records WHERE day=?''', (day,)).fetchall()
            repeated = False
            for old_machine, old_glass, old_time, old_dir in existing_records:
                if _fold(_windows_component(old_machine)) != _fold(machine):
                    continue
                if old_machine != candidate.machine_no:
                    raise ValueError('Machine names collide after sanitization')
                if _fold(_windows_component(old_glass)) != _fold(glass):
                    continue
                if old_glass != candidate.glass_id:
                    raise ValueError('PID names collide after sanitization')
                if datetime.fromisoformat(old_time).strftime('%H%M%S') == candidate.request_time.strftime('%H%M%S'):
                    raise ValueError('Repeated PID at the same second')
                repeated = True
            name = glass + ('_' + candidate.request_time.strftime('%H%M%S') if repeated else '')
            directory = '/'.join((day, machine, name))
            conn.execute('INSERT INTO nas_target_records VALUES (?,?,?,?,?,?,?,?)',
                         (candidate.record_id, day, machine, candidate.machine_no,
                          candidate.glass_id, candidate.request_time.isoformat(), directory, _fold(directory)))
        filename = _windows_component(candidate.source_path.name)
        stem, suffix = Path(filename).stem, Path(filename).suffix
        if candidate.generation:
            stem += f'_reinfer{candidate.generation}'
        subdir = {'side': '/side_white', 'within': '/within_spec'}.get(candidate.kind, '')
        target = directory + subdir + '/' + stem + suffix
        collision = conn.execute('SELECT kind,record_id,generation,source_id FROM nas_target_files WHERE target_key=?',
                                 (_fold(target),)).fetchone()
        if collision:
            if (candidate.kind != 'within' or collision[0] != 'within' or
                    collision[1] != candidate.record_id or collision[2] != candidate.generation or
                    collision[3] == candidate.source_id):
                raise ValueError('Different artifacts collide at target')
            target = directory + subdir + '/' + stem + f'_regen{candidate.source_id}' + suffix
        conn.execute('INSERT INTO nas_target_files VALUES (?,?,?,?,?,?,?,?)',
                     (identity, target, _fold(target), candidate.kind, path,
                      candidate.record_id, candidate.generation, candidate.source_id))
    except Exception as exc:
        conn.execute('ROLLBACK TO SAVEPOINT nas_allocate_target')
        if isinstance(exc, sqlite3.IntegrityError):
            raise ValueError('NAS target collision') from exc
        raise
    finally:
        conn.execute('RELEASE SAVEPOINT nas_allocate_target')
    return target
