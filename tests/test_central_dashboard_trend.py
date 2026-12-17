"""中控看板「歷史趨勢」：index.html / app.js / styles.css / 打包清單的內容級檢查。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read(name):
    return (ROOT / "central_dashboard" / name).read_text(encoding="utf-8")


def test_history_has_independent_trend_controls():
    history = _read("index.html").split('id="history-section"', 1)[1]
    assert history.index('id="history-date"') < history.index('id="trend-section"')
    trend = history.split('id="trend-section"', 1)[1].split('id="milestones-section"', 1)[0]
    for view in ("all", "line", "matrix"):
        assert f'data-view="{view}"' in trend
    for days in (7, 30, 90, 180):
        assert f'data-days="{days}"' in trend
    for shift in ("both", "day", "night"):
        assert f'data-shift-filter="{shift}"' in trend
    for name in ("from", "to", "line", "empty", "issues"):
        assert f'id="trend-{name}"' in trend
    assert "data-mode=" not in trend
    assert "data-shift=" not in trend


def test_trend_assets_available_offline_and_in_deployment():
    html = _read("index.html")
    manifest = (ROOT / "scripts" / "build_deploy_zip.py").read_text(encoding="utf-8")
    for name in ("chart.umd.min.js", "trend-data.js", "history-trend.js", "history-trend.css"):
        assert f'"./{name}"' in html
        assert (ROOT / "central_dashboard" / name).is_file()
        assert f'"central_dashboard/{name}"' in manifest
    assert html.index("./trend-data.js") < html.index("./history-trend.js") < html.index("./app.js")


def test_history_passes_actual_zone_lines_and_completed_shift_to_trend():
    app = _read("app.js")
    assert "trend.open(historyLinesForActiveZone(), activeProcessZone)" in app
    assert "latest: latestCompletedShift(now)" in app
    assert "trend?.close()" in app
    assert "api/shift_report/series?from=" in _read("trend-data.js")


def test_chart_supports_all_three_metrics_and_small_screens():
    renderer = _read("history-trend.js")
    styles = _read("history-trend.css")
    for phrase in ("AOI 排片率", "AI 排片率", "每線每班投入", "區間平均"):
        assert phrase in renderer
    for selector in (".trend-chart", ".trend-matrix", ".trend-axis", "@container"):
        assert selector in styles
    assert "window.openai" not in renderer
