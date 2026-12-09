import re
import shutil
import subprocess
from pathlib import Path

import pytest


def test_model_pool_toggle_clears_selection_and_ignores_an_older_series_response():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for the model Pool UI test")
    html = (Path(__file__).resolve().parents[1] / "templates/models.html").read_text(encoding="utf-8")
    toggle = re.search(r'<input\b[^>]*id="mlibPoolSameSeries"[^>]*>', html).group()
    assert "checked" not in toggle and 'onchange="loadRetrainPoolForBundle()"' in toggle
    start = html.index("async function loadRetrainPoolForBundle()")
    functions = html[start:html.index("function deleteTrainingData()", start)]
    script = """
const assert = require('node:assert/strict');
const elements = {};
const document = {getElementById: id => elements[id] ??= {value: '', checked: false}};
const el = document.getElementById;
let currentDetail = {machine_id: 'GN116BGEAT10S'}, poolRequestId = 0;
const renderText = String;
const requests = [];
function fetch(url) { return new Promise(resolve => {
  requests.push({params: new URL(url, 'http://test').searchParams, respond: machine_id =>
    resolve({ok: true, json: async () => ({total: 1, limit: 500, items: [{id:1, machine_id}]})})});
}); }
""" + functions + """
(async () => {
  el('mlibPoolLighting').value = 'W0F00000';
  el('mlibPoolZone').value = 'edge';
  const toggle = el('mlibPoolSameSeries'), body = el('mlibPoolBody');
  toggle.checked = true;
  const older = loadRetrainPoolForBundle();
  assert.equal(requests[0].params.get('include_same_series'), '1');
  toggle.checked = false;
  el('mlibPoolSelectAll').checked = true;
  const latest = loadRetrainPoolForBundle();
  assert.equal(el('mlibPoolSelectAll').checked, false);
  assert(!body.innerHTML.includes('pool-check'));
  assert.equal(requests[1].params.has('include_same_series'), false);
  for (const {params} of requests) {
    assert.equal(params.get('machine_id'), currentDetail.machine_id);
    assert.equal(params.get('lighting'), 'W0F00000');
    assert.equal(params.get('zone'), 'edge');
  }
  requests[1].respond('GN116BGEAT10S'); await latest;
  requests[0].respond('GN116BGEAT20S'); await older;
  assert(body.innerHTML.includes('GN116BGEAT10S'));
  assert(!body.innerHTML.includes('GN116BGEAT20S'));
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
    result = subprocess.run([node, "-"], input=script, capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
