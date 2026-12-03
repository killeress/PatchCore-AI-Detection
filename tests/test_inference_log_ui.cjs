// Run with: node --test tests/test_inference_log_ui.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {parseLog, missingModelNotice, readExplanationStream} = require('../static/js/inference-log.js');

test('explanation is requested only on click, remains retryable, and renders model text literally without a log', async () => {
    const fs = require('node:fs');
    const vm = require('node:vm');
    const source = fs.readFileSync(require.resolve('../static/js/inference-log.js'), 'utf8');
    const url = '/api/record/17/explain';
    const calls = [];
    const button = {dataset: {url}, addEventListener(event, fn) { this[event] = fn; }};
    const status = {dataset: {}};
    const element = () => ({
        children: [], append(...items) { this.children.push(...items); }, replaceChildren() { this.children = []; },
        set innerHTML(_) { throw new Error('explanation must be rendered as text'); },
    });
    const result = element();
    const document = {
        createElement: element,
        getElementById: id => ({'explain-record': button, 'explain-status': status, 'explain-result': result})[id],
        querySelectorAll: () => [], querySelector: () => null,
    };
    const literal = '<b>source text</b>';
    let expire;
    vm.runInNewContext(source, {document, AbortController, performance,
        setTimeout: (callback, delay) => { assert.equal(delay, 45000); expire = callback; return 1; },
        clearTimeout: () => { expire = null; },
        window: {CAPIInferenceErrors: {missingModelNotice}},
        fetch: async (path, init) => {
            calls.push([path, init.method]);
            if (calls.length === 1) return {ok: false, json: async () => ({error: '忙碌', trace_id: 'request-id'})};
            if (calls.length === 3) return new Promise((resolve, reject) => {
                init.signal.addEventListener('abort', () => reject(init.signal.reason));
            });
            const legacy = calls.length === 4;
            return {ok: true, json: async () => ({conclusion: literal,
                evidence_chain: ['異常標記（tile.2.is_anomaly）= true', '影像資料列 ID（image.1.result_id）= 987'],
                ...(legacy ? {} : {key_points: ['同一區塊最多有 2 點（上限 1 點，超標）']}),
                next_checks: [], missing_data: [legacy ? 'tile.2 的參數未保存' : '這筆紀錄未保存區塊的異常分數。'],
                trace_id: 'request-id-2'})};
        }});
    assert.equal(calls.length, 0);
    const first = button.click();
    assert.equal(button.disabled, true);
    await first;
    assert.equal(button.disabled, false);
    assert.equal(result.hidden, true);
    assert.match(status.textContent, /忙碌.*request-id.*查看/);
    assert.match(button.textContent, /重試/);
    await button.click();
    assert.equal(result.hidden, false);
    assert.equal(result.children[1].textContent, literal);
    assert.equal(result.children[2].textContent, '判定依據');
    assert.equal(result.children[3].children[0].textContent, '同一區塊最多有 2 點（上限 1 點，超標）');
    assert.equal(result.children[5].children[0].textContent, '這筆紀錄未保存區塊的異常分數。');
    assert.doesNotMatch(JSON.stringify(result), /tile\.2|image\.1/);
    assert.match(result.children.at(-1).textContent, /request-id-2/);
    const third = button.click();
    expire();
    await third;
    assert.equal(expire, null);
    assert.match(status.textContent, /逾時/);
    assert.equal(button.disabled, false);
    assert.deepEqual(calls, [[url, 'POST'], [url, 'POST'], [url, 'POST']]);
    await button.click();
    assert.equal(result.hidden, false);
    assert.equal(result.children[1].textContent, literal);
    assert.doesNotMatch(JSON.stringify(result), /判定依據|tile\.2|image\.1/);
});

test('explanation renders multimodal findings and replaces them with the saved BOMB result', async () => {
    const fs = require('node:fs');
    const vm = require('node:vm');
    const element = () => ({
        dataset: {}, children: [], append(...items) { this.children.push(...items); },
        replaceChildren(...items) { this.children = items; },
        set innerHTML(_) { throw new Error('plain text only'); },
    });
    const button = {dataset: {url: '/api/record/17/explain'}, addEventListener(event, fn) { this[event] = fn; }};
    const result = element(), footer = element(), status = element();
    const document = {
        createElement: element,
        getElementById: id => ({'explain-record': button, 'explain-result': result, 'explain-status': status, 'explain-meta': footer})[id],
        querySelectorAll: () => [], querySelector: () => null,
    };
    let now = 100;
    let bomb = false;
    const lightboxOpened = [];
    vm.runInNewContext(fs.readFileSync(require.resolve('../static/js/inference-log.js'), 'utf8'), {
        document, AbortController, performance: {now: () => now},
        window: {CAPIInferenceErrors: {missingModelNotice}, openLightbox: src => lightboxOpened.push(src)},
        setTimeout: (_, delay) => { assert.equal(delay, 45000); return 1; }, clearTimeout() {},
        fetch: async (url, options) => {
            assert.equal(url, '/api/record/17/explain');
            assert.equal(options.headers['X-CAPI-Feedback'], '1');
            now += 5460;
            if (bomb) return {ok: true, json: async () => ({
                suspected_cause: 'BOMB（模擬缺陷）', suspected_cause_code: 'bomb_simulation',
                conclusion: '這片判為 OK。WGF50500 有 BOMB（模擬缺陷）標記。', visual_tiles: [],
                metrics: {latency_ms: 5, status: 'bomb_simulation', token_usage: null},
            })};
            return {ok: true, json: async () => ({
                suspected_cause: '疑似漏檢：有檢出但分數偏低',
                suspected_cause_code: 'detected_low_score',
                visual_tiles: ['R0F00000 · AOI 點位 #1'],
                visual_summary: 'Heatmap 熱區集中於中央偏右，<b>原文</b>。',
                visual_previews: [
                    {label: 'R0F00000 · AOI 點位 #1', url: '/heatmaps/20261202/G1/heatmap_R0F_tile0.png'},
                    {label: '惡意連結', url: 'javascript:alert(1)'},
                ],
                conclusion: '這片判為 OK。R0F00000 · AOI 點位 #1 低於門檻。',
                key_points: ['R0F00000 · AOI 點位 #1 分數 0.44 低於門檻 0.5'],
                next_checks: ['優先核對：R0F00000 · AOI 點位 #1'],
                evidence_chain: [],
                missing_data: [],
                trace_id: 'mm-live',
                metrics: {latency_ms: 5400, status: 'ok',
                    token_usage: {prompt_tokens: 1400, completion_tokens: 150, total_tokens: 1550, reasoning_tokens: 0}},
            })};
        },
    });
    await button.click();
    assert.equal(result.hidden, false);
    assert.equal(status.textContent, '解讀完成');
    assert.equal(footer.hidden, false);
    const rendered = JSON.stringify(result);
    assert.match(rendered, /初步定因：疑似漏檢：有檢出但分數偏低/);
    assert.match(rendered, /已檢視組合圖：R0F00000 · AOI 點位 #1/);
    assert.match(rendered, /影像視覺判讀/);
    assert.match(rendered, /Heatmap 熱區集中於中央偏右，<b>原文<\/b>。/);
    assert.match(rendered, /\/heatmaps\/20261202\/G1\/heatmap_R0F_tile0\.png/);
    assert.doesNotMatch(rendered, /javascript:alert/);
    const summary = footer.children.map(child => child.textContent).join(' ');
    assert.match(summary, /5\.46 秒.*1,550 tokens.*輸入 1,400.*輸出 150.*mm-live/);

    bomb = true;
    await button.click();
    assert.equal(result.children[0].children[0].textContent, 'BOMB（模擬缺陷）');
    assert.doesNotMatch(JSON.stringify(result), /已檢視組合圖|影像視覺判讀|初步定因/);
    assert.match(footer.children.map(child => child.textContent).join(' '), /0 tokens（未呼叫模型）/);
});

test('incomplete thinking stream cannot produce a verdict', async () => {
    const body = new ReadableStream({start(c) {
        c.enqueue(new TextEncoder().encode('{"type":"start"}\n{"type":"res'));
        c.close();
    }});
    await assert.rejects(readExplanationStream({body}, () => {}), /串流中斷/);
});

test('operators can retry and edit feedback, and a late save stays with its original call', async () => {
    const fs = require('node:fs');
    const vm = require('node:vm');
    const element = () => ({
        children: [], dataset: {}, attrs: {},
        addEventListener(event, callback) { this[event] = callback; },
        setAttribute(name, value) { this.attrs[name] = value; },
        append(...items) { this.children.push(...items); },
        replaceChildren() { this.children.length = 0; },
    });
    function newForm() {
        const form = element(), status = element(), controls = {}, editor = {hidden: true};
        form.elements = {helpful: element(), improve: element(), comment: {value: ''}};
        form.querySelector = key => ({fieldset: controls, '#explain-feedback-detail': editor, '[role="status"]': status})[key];
        form.querySelectorAll = () => [{value: 'numeric_spec'}, {value: 'unclear'}];
        form.reset = () => { form.elements.comment.value = ''; };
        return form;
    }
    const run = element(), result = element(), status = element();
    run.dataset.url = '/api/record/7/explain';
    const document = {
        createElement: element, querySelectorAll: () => [], querySelector: () => null,
        getElementById: id => ({'explain-record': run, 'explain-result': result, 'explain-status': status,
            'explain-feedback-template': {content: {firstElementChild: {cloneNode: newForm}}}})[id],
    };
    const submissions = [];
    let callId = 0, respond;
    vm.runInNewContext(fs.readFileSync(require.resolve('../static/js/inference-log.js'), 'utf8'), {
        document, AbortController, performance, setTimeout, clearTimeout, window: {CAPIInferenceErrors: {missingModelNotice}},
        fetch: async (url, options) => {
            if (url === run.dataset.url) {
                assert.equal(options.headers['X-CAPI-Feedback'], '1');
                callId += 1;
                return {ok: true, json: async () => ({conclusion: 'OK', feedback: {call_id: callId, token: 'token-' + callId}})};
            }
            assert.equal(url, '/api/ai-usage/feedback');
            assert.equal(options.method, 'POST');
            submissions.push(JSON.parse(options.body));
            return new Promise(resolve => { respond = ok => resolve({ok, json: async () => ({ok})}); });
        },
    });
    await run.click();
    const form = result.children.at(-1), message = form.querySelector('[role="status"]');
    form.elements.improve.click();
    assert.equal(form.elements.improve.attrs['aria-expanded'], 'true');
    assert.equal(submissions.length, 0);
    form.elements.comment.value = ' 規格有誤 ';
    const submit = () => form.submit({preventDefault() {}});
    const failed = submit();
    respond(false);
    await failed;
    assert.match(message.textContent, /再送出一次/);
    const retried = submit();
    respond(true);
    await retried;
    assert.equal(form.elements.improve.attrs['aria-pressed'], 'true');
    assert.equal(form.elements.improve.attrs['aria-expanded'], 'false');
    assert.deepEqual(submissions[1], {call_id: 1, token: 'token-1', rating: 'needs_improvement',
        reasons: ['numeric_spec', 'unclear'], comment: '規格有誤'});
    const lateSave = form.elements.helpful.click();
    await run.click();
    const next = result.children.at(-1);
    assert.notEqual(next, form);
    respond(true);
    await lateSave;
    assert.equal(next.querySelector('[role="status"]').textContent, undefined);
    assert.equal(form.elements.helpful.attrs['aria-pressed'], 'true');
    assert.deepEqual(submissions[2], {call_id: 1, token: 'token-1', rating: 'helpful', reasons: [], comment: ''});
    const freshSave = next.elements.helpful.click();
    respond(true);
    await freshSave;
    assert.equal(submissions[3].call_id, 2);
    assert.match(next.querySelector('[role="status"]').textContent, /已收到回饋/);
});

test('stage NG counts do not become final panel decisions', () => {
    const result = parseLog('[v2] W0F00000: tiles=15 (inner=15, edge=0), NG=15, infer 0.33s\nPanel X 總耗時 57.92s | 前置=10.51s | 6 lighting(s), 6 NG');
    assert.match(result.decision, /未提供/);
    assert.match(result.events[0].message, /階段 NG 15/);
    assert.equal(result.overview, '面板 X · 推論流程 57.92 秒');
});
test('final conversion takes precedence over intermediate NG, including production OK-i format', () => {
    const result = parseLog('[WITHIN_SPEC_INFERENCE] 原始 AI=NG，已執行規格內檢查，結果=not_within_spec\n[WITHIN_SPEC_INFERENCE] 原始 AI=NG，符合規格內，最終判定 OK-i');
    assert.match(result.decision, /^OK-i/);
});

test('side conversion identifies OK-s and retains the per-point release reason', () => {
    const line = '[SIDE_WHITE_INFERENCE] 原始 AI=NG，最終判定 OK-s；側拍轉 OK：A1 AOI 位置 5 產品 px 容錯內未發現異常';
    const result = parseLog(line);
    assert.equal(result.decision, 'OK-s · 側拍轉 OK，已轉為放行');
    assert.match(result.events[0].message, /A1.*5 產品 px/);
    assert.equal(result.events[0].raw, line);
});
test('repeated warnings aggregate but retain original timestamps and lines', () => {
    const line = '[2026-09-14 14:57:43] WARNING [capi.preprocess] [boundary] reject non-linear vertical edge: residual_p95=23.2px > 15.5px (54 samples)';
    const result = parseLog(line+'\r\n'+line.replace('14:57:43','14:58:02'));
    assert.equal(result.alerts.length, 1);
    assert.equal(result.alerts[0].count, 2);
    assert.equal(result.events[1].time, '14:58:02');
    assert.equal(result.alerts[0].lines[0],line);
});
test('specification details and unknown formats are losslessly preserved', () => {
    const line = '  - B0F00000 AOI點未檢出：數量 5 > 0 [NG]；tile 1 AOI(1419,861)；結果=NG';
    const unknown = '<img src=x onerror=alert(1)> future-format P:3';
    const result = parseLog(line+'\n'+unknown);
    assert.equal(result.specs[0][0],'B0F00000 AOI點未檢出');
    assert.match(result.specs[0][1],/AOI\(1419,861\)/);
    assert.equal(result.events[1].raw,unknown);
    assert.equal(result.events[1].message,unknown);
});
test('empty and partial logs do not invent results or timing', () => {
    const result = parseLog('');
    assert.equal(result.timings.length,0);
    assert.equal(result.specs.length,0);
    assert.match(result.decision,/未提供/);
});

test('model summary distinguishes per-zone methods and preserves inference weight settings', () => {
    const soft = '[MODEL_TRAINING] ' + JSON.stringify({lighting:'G0F00000',zone:'inner',mode:'softpatch_plus_v1',discriminator:'lof_gaussian',soft_weight:true,weight_strength:1,weight_min:1,weight_max:1.8,model_path:'/model/G0F00000-inner.pt'});
    const plain = '[MODEL_TRAINING] ' + JSON.stringify({lighting:'G0F00000',zone:'edge',mode:'off',model_path:'/model/G0F00000-edge.pt'});
    const result = parseLog([soft, plain, soft].join('\n'));
    assert.equal(result.models.length, 2);
    assert.equal(result.models[0].unit, 'G0F00000 / INNER');
    assert.match(result.models[0].mode, /SoftPatch\+/);
    assert.match(result.models[0].settings, /LOF＋Gaussian；推論權重開啟；強度 1；實際倍率 1.00～1.80/);
    assert.equal(result.models[1].mode, 'PatchCore（清洗關閉）');
    assert.match(result.events[0].message, /使用模型/);
});

test('missing metadata and malformed markers cannot be mistaken for baseline or SoftPatch+', () => {
    assert.equal(parseLog('loaded /model/SoftPatch.pt').models.length, 0);
    assert.equal(parseLog('[MODEL_TRAINING] {broken').models.length, 0);
    const result = parseLog('[MODEL_TRAINING] '+JSON.stringify({mode:'unknown',lighting:'G0F00000',zone:'inner'}));
    assert.equal(result.models[0].mode, '訓練清洗方式未記錄');
    const soft = parseLog('[MODEL_TRAINING] '+JSON.stringify({mode:'softpatch_plus_v1',lighting:'G0F00000',zone:'inner',soft_weight:false,weight_strength:0,model_path:'<img src=x onerror=alert(1)>'}));
    assert.match(soft.models[0].settings, /評分設定未記錄；推論權重關閉；強度 0/);
    assert.equal(soft.models[0].path, '<img src=x onerror=alert(1)>');
});

test('SoftPatch zone summaries preserve independent boundary protection and scoring settings', () => {
    const log = ['inner', 'edge'].map(zone => '[MODEL_TRAINING] ' + JSON.stringify({
        lighting: 'G0F00000', zone, mode: 'softpatch_plus_v1',
        context_overlap: zone === 'edge', projection_dim: 32, reference_size: 2048,
    })).join('\n');
    const result = parseLog(log);
    assert.match(result.models[0].settings, /重疊／邊界保護關閉/);
    assert.match(result.models[1].settings, /重疊／邊界保護開啟；評分維度 32；參考上限 2048/);
});

test('legacy missing screen errors explain retraining and override incomplete decisions', () => {
    const error = "[v2] U0F00000/inner tile(1608,1080) 推論失敗: 'U0F00000'";
    const raw = `[2026-09-28 12:56:13] ERROR [capi.server] Inference error: ${error}`;
    const result = parseLog(`[WITHIN_SPEC_INFERENCE] 原始 AI=NG，符合規格內，最終判定 OK-i\n${raw}\nRuntimeError: ${error}`);
    assert.equal(result.decision, '檢測未完成 · 需要重新訓練模型');
    assert.match(result.modelNotice.message, /U0F00000（內部）/);
    assert.match(result.modelNotice.action, /正常圖片重新訓練/);
    assert.match(result.modelNotice.action, /啟用更新後的模型套件/);
    assert.equal(result.alerts.length, 1);
    assert.equal(result.alerts[0].count, 2);
    assert.equal(result.events[1].raw, raw);
    assert.equal(result.events[2].level, 'error');
});

test('persisted error without a log and missing zone mappings also give actionable notices', () => {
    const error = "ERR:INFERENCE_FAILED (RuntimeError: [v2] U0F00000/inner tile(1608,1080) 推論失敗: 'U0F00000')";
    assert.equal(missingModelNotice(error).title, '需要重新訓練模型');
    const zones = parseLog("[v2] W0F00000/edge tile(0,0) 推論失敗: 'edge'\n[v2] U0F00000/inner tile(2,3) 推論失敗: 'U0F00000'");
    assert.match(zones.modelNotice.message, /W0F00000（邊緣）.*U0F00000（內部）/);
});

test('other failures and successful runs never suggest retraining for a missing model', () => {
    for (const raw of [
        '', "KeyError: 'U0F00000'",
        '[v2] U0F00000/inner tile(1608,1080) 推論失敗: CUDA out of memory',
        "[v2] U0F00000/inner tile(1608,1080) 推論失敗: 'pred_score'",
        'U0F00000_130007.tif → inner: ? (thr=0.750), edge: ? (thr=0.750)',
        '[v2] U0F00000: tiles=3 (inner=3, edge=0), NG=0, infer 0.33s',
        '[v2] <img src=x onerror=alert(1)>/inner tile(0,0) 推論失敗: \'inner\'',
    ]) {
        assert.equal(missingModelNotice(raw), null, raw);
        assert.equal(parseLog(raw).modelNotice, null, raw);
    }
});
