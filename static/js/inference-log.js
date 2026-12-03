/* Read-only presentation of persisted logs. Unknown formats remain accessible verbatim. */
(function () {
    'use strict';
    const stages = {image_list: '建立影像清單', mark_primary: '主要定位標記偵測', mark_fallback: '備用定位標記偵測', mark_read_locate_recognize: '讀取及辨識定位標記', omit_read_check: '讀取灰塵檢查影像'};
    const {missingModelNotice} = typeof module !== 'undefined' && module.exports
        ? require('../../central_dashboard/inference-errors.js') : window.CAPIInferenceErrors;
    function trainingModel(raw) {
        const marker = '[MODEL_TRAINING] ';
        const start = raw.indexOf(marker);
        if (start < 0) return null;
        let data;
        try { data = JSON.parse(raw.slice(start + marker.length)); } catch (_) { return null; }
        if (!data || typeof data !== 'object' || Array.isArray(data) || typeof data.mode !== 'string') return null;
        const label = value => typeof value === 'string' && value ? value : '未記錄';
        const modes = {off: 'PatchCore（清洗關閉）', knn_cosine_q99_v1: 'PatchCore＋KNN 百分位清洗', context_overlap_adaptive_v1: 'PatchCore＋重疊上下文清洗', softpatch_plus_v1: 'SoftPatch+（Tile 適配）'};
        const details = [];
        if (data.mode === 'softpatch_plus_v1') {
            details.push(({lof: 'LOF', lof_gaussian: 'LOF＋Gaussian'})[data.discriminator] || '評分設定未記錄');
            details.push(data.soft_weight === true ? '推論權重開啟' : data.soft_weight === false ? '推論權重關閉' : '權重開關未記錄');
            if (typeof data.weight_strength === 'number' && Number.isFinite(data.weight_strength)) details.push(`強度 ${data.weight_strength}`);
            if (typeof data.context_overlap === 'boolean') details.push(`重疊／邊界保護${data.context_overlap ? '開啟' : '關閉'}`);
            if (Number.isInteger(data.projection_dim)) details.push(`評分維度 ${data.projection_dim}`);
            if (Number.isInteger(data.reference_size)) details.push(`參考上限 ${data.reference_size}`);
            if ([data.weight_min, data.weight_max].every(v => typeof v === 'number' && Number.isFinite(v))) {
                details.push(`實際倍率 ${data.weight_min.toFixed(2)}～${data.weight_max.toFixed(2)}`);
            }
        }
        const zone = ({inner: 'INNER', edge: 'EDGE', shared: '共用'})[data.zone] || label(data.zone);
        return {unit: `${label(data.lighting)} / ${zone}`, mode: modes[data.mode] || '訓練清洗方式未記錄', settings: details.join('；') || '—', path: label(data.model_path)};
    }
    function describe(raw) {
        let m;
        const missing = missingModelNotice(raw);
        if (missing) return `${missing.title}：${missing.message}`;
        const model = trainingModel(raw);
        if (model) return `使用模型：${model.unit} · ${model.mode}${model.settings === '—' ? '' : ' · ' + model.settings} · ${model.path}`;
        if ((m = raw.match(/\[stage\] (\S+) elapsed_ms=([\d.]+)/))) return `${stages[m[1]] || (m[1].startsWith('aoi_raw_bounds:') ? '取得 AOI 原圖邊界：' + m[1].slice(15) : m[1])} · ${(Number(m[2]) / 1000).toFixed(2)} 秒`;
        if ((m = raw.match(/\[image-io\] source=(.*?) flags=.*?cache=(\w+).*?total_ms=([\d.]+)/))) return `影像讀取：${m[1]} · ${m[2] === 'hit' ? '使用快取' : '重新讀取'} · ${(Number(m[3]) / 1000).toFixed(2)} 秒`;
        if (raw.includes('no dot-matrix mark candidate found')) return '未偵測到點陣定位標記；詳見原始紀錄。';
        if (raw.includes('large-panel raw boundary skipped')) return '大面板邊界流程未採用，改用既有流程。';
        if ((m = raw.match(/reject non-linear (vertical|horizontal) edge: residual_p95=([\d.]+)px > ([\d.]+)px/))) return `${m[1] === 'vertical' ? '垂直' : '水平'}邊緣未通過直線檢查：偏差 ${m[2]} px，門檻 ${m[3]} px。`;
        if (raw.includes('BOMB_FORCE')) return '炸彈區域強制偵測未啟用，使用 AOI 報告座標（後續座標比對另行記錄）。';
        if (raw.includes('OMIT OK:')) return '灰塵檢查影像：系統回報檢查通過（OMIT OK）。';
        if ((m = raw.match(/\[v2\] (\w+): (?:bright_spot |half_spot )?tiles=(\d+).*?NG=(\d+), infer ([\d.]+)s/))) return `${m[1]} · 檢測 ${m[2]} 個區塊，階段 NG ${m[3]} 個 · ${m[4]} 秒`;
        if ((m = raw.match(/BOMB match: (.+)/))) return `炸彈座標比對結果：${m[1].replace('UNKNOWN', '未定（UNKNOWN）')}`;
        if ((m = raw.match(/^(.*?)Tile@.*?AOI\(([^)]+)\).*?Score:([\d.]+).*?PER_REGION: (\d+)real\+(\d+)dust -> (\w+)/))) return `AOI ${m[2]} · 異常分數 ${m[3]} · 缺陷區域 ${m[4]}、灰塵區域 ${m[5]} · 階段判定 ${m[6]}`;
        return raw.replace(/^\[[^\]]+\]\s+(?:INFO|WARNING|ERROR|DEBUG|CRITICAL)\s+\[[^\]]+\]\s*/, '').replace(/^\[v2\]\s*/, '');
    }
    function parseLog(text) {
        const events = []; const specs = []; const timings = []; const alerts = new Map(); const models = new Map();
        let decision = '紀錄未提供可辨識的最終規格判定', overview = '', report = '';
        for (const raw of text.split(/\r?\n/).filter(line => line.trim())) {
            const message = describe(raw);
            const level = missingModelNotice(raw) || /\b(ERROR|CRITICAL)\b|Traceback/.test(raw) ? 'error' : /\bWARNING\b|no dot-matrix|large-panel raw boundary skipped|BOMB_FORCE/.test(raw) ? 'attention' : 'info';
            const time = (raw.match(/^\[\d{4}-\d\d-\d\d ([\d:]+)\]/) || [,''])[1];
            const event = {raw, message, level, time}; events.push(event);
            const model = trainingModel(raw);
            if (model) models.set(JSON.stringify(model), model);
            if (level !== 'info') {
                const key = message;
                if (!alerts.has(key)) alerts.set(key, {message, level, count: 0, lines: []});
                const alert = alerts.get(key); alert.count++; alert.lines.push(raw);
            }
            let m;
            if ((m = raw.match(/\[WITHIN_SPEC_INFERENCE\].*?結果=([^\s；]+)/))) {
                decision = ({not_within_spec: 'NG · 規格內檢查未通過', within_spec: '規格內檢查通過'})[m[1]] || `規格判定：${m[1]}`;
            }
            if (/\[WITHIN_SPEC_INFERENCE\].*最終判定 OK-i/.test(raw)) decision = 'OK-i · 符合規格內，已轉為放行';
            if (/\[SIDE_WHITE_INFERENCE\].*最終判定 OK-s/.test(raw)) decision = 'OK-s · 側拍轉 OK，已轉為放行';
            if (raw.includes('AOI Report: 解析到')) report = message.replace('AOI Report: ', '');
            if ((m = raw.match(/Panel (\S+) 總耗時 ([\d.]+)s/))) {
                overview = `面板 ${m[1]} · 推論流程 ${m[2]} 秒`;
                timings.length = 0;
                for (const t of raw.matchAll(/(前置|預處理|Tile準備|GPU推論|後處理\/收尾)=([\d.]+)s/g)) timings.push([({Tile準備:'檢測區塊準備',GPU推論:'推論／亮點檢測'})[t[1]] || t[1], `${t[2]} 秒`]);
            }
            if ((m = raw.match(/\[within-spec\].*decision_ms=([\d.]+)/))) timings.push(['後續規格判定', `${(Number(m[1])/1000).toFixed(2)} 秒`]);
            if (/^\s*- .*結果=/.test(raw)) {
                const parts = raw.trim().replace(/^-\s*/, '').split(/[：:]/);
                specs.push([parts.shift(), parts.join('：').replace(/；/g, '\n')]);
            }
        }
        const modelNotice = missingModelNotice(text);
        if (modelNotice) decision = '檢測未完成 · 需要重新訓練模型';
        return {events, specs, timings, models: [...models.values()], alerts: [...alerts.values()], decision, overview, report, modelNotice};
    }
    async function readExplanationStream(response, onThought, onFinalizingAfterLimit) {
        if (!response.body || !response.body.getReader) throw new Error('此瀏覽器無法讀取串流，請使用快速解讀。');
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let pending = '';
        try {
            while (true) {
                const {value, done} = await reader.read();
                pending += done ? decoder.decode() : decoder.decode(value, {stream: true});
                const lines = pending.split('\n');
                pending = lines.pop();
                for (const line of lines) {
                    if (!line.trim()) continue;
                    const event = JSON.parse(line);
                    if (event.type === 'reasoning') onThought(event.text);
                    if (event.type === 'waiting' && event.phase === 'finalizing_after_limit') onFinalizingAfterLimit?.();
                    if (event.type === 'result' || event.type === 'error') return event.data;
                }
                if (done) throw new Error('串流中斷，尚未收到完整的判定說明。');
            }
        } finally {
            try { await reader.cancel(); } finally { reader.releaseLock(); }
        }
    }

    if (typeof module !== 'undefined' && module.exports) module.exports = {parseLog, describe, missingModelNotice, readExplanationStream};
    if (typeof document === 'undefined') return;
    document.querySelectorAll('[data-inference-error]').forEach(card => {
        const original = card.querySelector('[data-error-raw]');
        const notice = missingModelNotice(original.textContent);
        if (!notice) return;
        card.querySelector('h3').textContent = notice.title;
        appendModelNotice(card, notice);
        const details = disclosure(card, '原始錯誤（供查修）');
        details.append(original);
    });
    function showRunMetrics(footer, data, started) {
        if (!footer) return;
        const metrics = data?.metrics;
        const elapsed = node('strong', `耗時 ${((performance.now() - started) / 1000).toFixed(2)} 秒`);
        elapsed.title = '從按下解讀到收到結果的時間。';
        if (metrics) elapsed.title += `解讀服務處理 ${(metrics.latency_ms / 1000).toFixed(2)} 秒。`;
        footer.replaceChildren(elapsed);
        const usage = metrics?.token_usage;
        if (['cached', 'no_evidence', 'bomb_simulation'].includes(metrics?.status)) {
            const source = metrics.status === 'cached' ? '快取' : '未呼叫模型';
            footer.append(node('span', `本次 0 tokens（${source}）`));
        } else if (usage) {
            const number = n => n.toLocaleString('zh-TW');
            const reasoning = Number.isInteger(usage.reasoning_tokens) ? `（含思考 ${number(usage.reasoning_tokens)}）` : '';
            footer.append(node('strong', `總計 ${number(usage.total_tokens)} tokens`),
                node('span', `輸入 ${number(usage.prompt_tokens)} · 輸出 ${number(usage.completion_tokens)}${reasoning}`));
        } else {
            footer.append(node('span', 'Token 用量未回報'));
        }
        if (data?.trace_id) footer.append(node('span', `追蹤編號 ${data.trace_id}`, 'il-trace'));
        footer.hidden = false;
    }

    function appendFeedback(result, feedback) {
        if (!Number.isSafeInteger(feedback?.call_id) || feedback.call_id < 1 || !feedback.token) return;
        const template = document.getElementById('explain-feedback-template');
        if (!template) return;
        const form = template.content.firstElementChild.cloneNode(true);
        const controls = form.querySelector('fieldset');
        const helpful = form.elements.helpful;
        const improve = form.elements.improve;
        const editor = form.querySelector('#explain-feedback-detail');
        const status = form.querySelector('[role="status"]');

        function showEditor(open) {
            editor.hidden = !open;
            improve.setAttribute('aria-expanded', String(open));
        }

        async function save(rating) {
            if (controls.disabled) return;
            const needsDetails = rating === 'needs_improvement';
            const reasons = needsDetails ? Array.from(form.querySelectorAll('[name="reason"]:checked'), input => input.value) : [];
            const comment = needsDetails ? form.elements.comment.value.trim() : '';
            controls.disabled = true;
            status.textContent = '正在送出回饋…';
            const controller = new AbortController();
            const timeout = setTimeout(() => controller.abort(), 15000);
            try {
                const response = await fetch('/api/ai-usage/feedback', {
                    method: 'POST', headers: {'Content-Type': 'application/json'}, signal: controller.signal,
                    body: JSON.stringify({call_id: feedback.call_id, token: feedback.token, rating, reasons, comment}),
                });
                const reply = await response.json();
                if (!response.ok) {
                    if (typeof reply?.error !== 'string') throw new Error();
                    status.textContent = reply.error;
                    return;
                }
                if (reply?.ok !== true) throw new Error();
                helpful.setAttribute('aria-pressed', String(!needsDetails));
                improve.setAttribute('aria-pressed', String(needsDetails));
                if (!needsDetails) form.reset();
                showEditor(false);
                status.textContent = '已收到回饋，可點選按鈕修改。';
            } catch {
                status.textContent = '無法確認回饋是否已儲存，請再送出一次。';
                return;
            } finally {
                clearTimeout(timeout);
                controls.disabled = false;
            }
            if (needsDetails && form.isConnected && document.activeElement === document.body) improve.focus();
        }

        helpful.addEventListener('click', () => save('helpful'));
        improve.addEventListener('click', () => {
            showEditor(editor.hidden);
            status.textContent = '';
        });
        form.addEventListener('submit', event => {
            event.preventDefault();
            if (!editor.hidden) return save('needs_improvement');
        });
        result.append(form);
    }

    const explainButton = document.getElementById('explain-record');
    if (explainButton) explainButton.addEventListener('click', async () => {
        if (explainButton.disabled) return;
        const status = document.getElementById('explain-status');
        const result = document.getElementById('explain-result');
        const footer = document.getElementById('explain-meta');
        const started = performance.now();
        let data;
        explainButton.disabled = true;
        explainButton.textContent = '解讀中…';
        if (footer) footer.hidden = true;
        result.hidden = true;
        result.replaceChildren();
        status.dataset.state = 'loading';
        status.textContent = '正在讀取判定資料…';
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 45000);
        try {
            const response = await fetch(explainButton.dataset.url, {
                method: 'POST', headers: {'X-CAPI-Feedback': '1'}, signal: controller.signal,
            });
            data = await response.json();
            if (!response.ok || data.error) {
                const trace = !footer && data.trace_id ? `（追蹤編號 ${data.trace_id}）` : '';
                throw new Error((data.error || 'AI 解讀服務暫時無法使用。') + trace);
            }
            if (data.suspected_cause || data.visual_tiles?.length) {
                const row = node('div', undefined, 'il-cause-row');
                if (data.suspected_cause) {
                    const label = data.suspected_cause_code === 'bomb_simulation'
                        ? data.suspected_cause : `初步定因：${data.suspected_cause}`;
                    const badge = node('span', label, 'il-cause-badge');
                    if (data.suspected_cause_code) badge.dataset.cause = data.suspected_cause_code;
                    row.append(badge);
                }
                if (data.visual_tiles?.length) {
                    row.append(node('span', `已檢視組合圖：${data.visual_tiles.join('、')}`, 'il-visual-badge'));
                }
                result.append(row);
            }
            result.append(node('strong', '判定說明'), node('p', data.conclusion, 'il-conclusion'));
            const previews = Array.isArray(data.visual_previews)
                ? data.visual_previews.filter(item => typeof item?.url === 'string' && item.url.startsWith('/heatmaps/'))
                : [];
            if (data.visual_summary || previews.length) {
                result.append(node('strong', '影像視覺判讀'));
                if (data.visual_summary) {
                    result.append(node('p', data.visual_summary, 'il-visual-summary'));
                }
                if (previews.length) {
                    const gallery = node('div', undefined, 'il-visual-gallery');
                    previews.forEach(item => {
                        const figure = node('figure', undefined, 'il-visual-card');
                        const caption = node('figcaption', item.label || '切片熱力組合圖');
                        const img = node('img');
                        img.src = item.url;
                        img.alt = item.label ? `${item.label} 熱力組合圖` : '切片熱力組合圖';
                        img.loading = 'lazy';
                        img.title = '點擊放大檢視熱力組合圖';
                        img.addEventListener?.('click', () => {
                            if (typeof window.openLightbox === 'function') window.openLightbox(img.src);
                            else window.open?.(img.src, '_blank', 'noopener');
                        });
                        figure.append(caption, img);
                        gallery.append(figure);
                    });
                    result.append(gallery);
                }
            }
            const sections = [['key_points', '判定依據'], ['next_checks', '建議排查']];
            // Older services return lists of internal field names for missing data.
            if (Array.isArray(data.key_points)) sections.push(['missing_data', '缺少的資料']);
            for (const [key, label] of sections) {
                if (!data[key]?.length) continue;
                const list = node('ul');
                data[key].forEach(text => list.append(node('li', text)));
                result.append(node('strong', label), list);
            }
            if (!footer) result.append(node('small', `追蹤編號 ${data.trace_id}`));
            appendFeedback(result, data.feedback);
            result.hidden = false;
            status.dataset.state = 'done';
            status.textContent = '解讀完成';
            explainButton.textContent = '重新解讀';
        } catch (error) {
            let message = error.message;
            if (error.name === 'AbortError') message = 'AI 解讀逾時，請稍後重試。';
            else if (error instanceof TypeError || error instanceof SyntaxError) message = '無法取得 AI 解讀，請稍後重試。';
            status.dataset.state = 'error';
            status.textContent = message + ' 可繼續查看本頁的推論紀錄。';
            explainButton.textContent = '重試 AI 解讀';
        } finally {
            clearTimeout(timeout);
            showRunMetrics(footer, data, started);
            explainButton.disabled = false;
        }
    });
    const root = document.querySelector('.il-log');
    if (!root) return;
    const find = selector => root.querySelector(selector);
    const raw = find('#inference-log').textContent;
    let parsed, initialized = false, pageSize = 100;
    function node(tag, text, className) {
        const el = document.createElement(tag);
        if (text !== undefined) el.textContent = text;
        if (className) el.className = className;
        return el;
    }
    function disclosure(parent, title, open = false) {
        const d = node('details'); d.open = open; d.append(node('summary', title)); parent.append(d); return d;
    }
    function appendModelNotice(parent, notice) {
        const box = node('div', undefined, 'il-model-notice');
        box.append(node('p', notice.message), node('p', notice.action));
        const links = node('div', undefined, 'il-model-actions');
        for (const [label, href] of [['前往重新訓練', '/train/new'], ['模型管理', '/models']]) {
            const link = node('a', label); link.href = href; links.append(link);
        }
        box.append(links); parent.append(box);
    }
    function table(parent, headings, rows) {
        const wrapper = node('div', undefined, 'il-table'), tbl = node('table'), head = node('thead'), body = node('tbody'), tr = node('tr');
        headings.forEach(h => { const th = node('th', h); th.scope = 'col'; tr.append(th); }); head.append(tr);
        rows.forEach(row => { const r = node('tr'); row.forEach(value => { const td = node('td'); String(value).split('\n').forEach((line, i) => { if(i) td.append(node('br')); const text = line.replace(/單Tile/g, '單區塊').replace(/\[NG\]/g, '【超標】').replace(/\[OK\]/g, '【合格】').replace(/結果=NG/g, '結果：未通過').replace(/結果=OK/g, '結果：通過'); td.append(node('span', text, /\[NG\]|結果=NG/.test(line) ? 'il-error' : '')); }); r.append(td); }); body.append(r); });
        tbl.append(head, body); wrapper.append(tbl); parent.append(wrapper);
    }
    function initialize() {
        if (initialized) return; initialized = true; parsed = parseLog(raw);
        const summary = find('#il-summary'); summary.append(node('strong', parsed.decision), node('p', parsed.overview || '耗時摘要未記錄'), node('p', parsed.report));
        if (parsed.modelNotice) appendModelNotice(summary, parsed.modelNotice);
        const models = disclosure(summary, `本次使用模型（${parsed.models.length} 組）`, true);
        if (parsed.models.length) table(models, ['光源／區域', '訓練方式', '推論權重／評分', '模型檔案'], parsed.models.map(m => [m.unit, m.mode, m.settings, m.path]));
        else models.append(node('p', '此紀錄未保存模型訓練方式，無法判定是否使用 SoftPatch+。'));
        if (parsed.specs.length) {
            const failed = parsed.specs.filter(row => /結果=NG/.test(row[1]));
            summary.append(node('p', `規格檢查 ${parsed.specs.length} 項，其中 ${failed.length} 項未通過；可展開查看尺寸、點數與 AOI 點檢出狀態。`));
        }
        const reasons = disclosure(summary, `規格判定明細（${parsed.specs.length} 項）`);
        if (parsed.specs.length) table(reasons, ['光源／檢查項目', '量測、門檻及結果'], parsed.specs);
        else reasons.append(node('p', '沒有可辨識的規格明細，請查看詳細紀錄或原始 Log。'));
        const alerts = disclosure(summary, `處理提醒（${parsed.alerts.reduce((n,a)=>n+a.count,0)} 筆）`);
        parsed.alerts.forEach(a => { const d = disclosure(alerts, `${a.message}（${a.count} 次）`); d.className = a.level === 'error' ? 'il-error' : 'il-warning'; d.append(node('pre', a.lines.join('\n'))); });
        if (!parsed.alerts.length) alerts.append(node('p', '沒有辨識到提醒或錯誤；完整內容仍可在原始 Log 查看。'));
        const times = disclosure(summary, '各階段耗時');
        if(parsed.timings.length) table(times, ['階段', '耗時'], parsed.timings); else times.append(node('p', '此紀錄未提供階段耗時摘要。'));
        summary.append(node('p', '摘要依紀錄文字整理；階段 NG 數量不等於最終缺陷數量。未辨識格式保留原文。', 'il-muted'));
        renderEvents();
    }
    function renderEvents() {
        const query = find('input').value.trim().toLowerCase(), level = find('select').value;
        const events = parsed.events.filter(e => (level === 'all' || (level === 'attention' ? e.level !== 'info' : e.level === 'error')) && (e.raw + ' ' + e.message).toLowerCase().includes(query));
        const target = find('.il-events'); target.replaceChildren();
        events.slice(0,pageSize).forEach(e => { const d = disclosure(target, `${e.time ? e.time + ' · ' : ''}${e.level === 'error' ? '錯誤 · ' : e.level === 'attention' ? '提醒 · ' : ''}${e.message}`); d.className = 'il-event-title ' + (e.level === 'error' ? 'il-error' : e.level === 'attention' ? 'il-warning' : ''); d.append(node('pre', e.raw)); });
        if (!events.length) target.append(node('p', '沒有符合條件的紀錄。'));
        find('.il-count').textContent = `${events.length} 筆，顯示 ${Math.min(pageSize,events.length)} 筆`;
        find('.il-more').hidden = events.length <= pageSize;
    }
    const tabs = [...root.querySelectorAll('[role=tab]')];
    function activate(tab) {
        tabs.forEach(t => { const active = t === tab; t.setAttribute('aria-selected', String(active)); t.tabIndex = active ? 0 : -1; find('#il-' + t.dataset.view).hidden = !active; });
    }
    tabs.forEach((tab,i) => {
        tab.addEventListener('click', () => activate(tab));
        tab.addEventListener('keydown', e => { let index; if(e.key==='ArrowRight') index=(i+1)%tabs.length; if(e.key==='ArrowLeft') index=(i+tabs.length-1)%tabs.length; if(e.key==='Home') index=0; if(e.key==='End') index=tabs.length-1; if(index!==undefined){e.preventDefault();activate(tabs[index]);tabs[index].focus();} });
    });
    function expand(on) { root.classList.toggle('il-expanded',on); const b=find('[data-action=expand]'); b.textContent=on?'還原':'放大'; b.setAttribute('aria-pressed',String(on)); }
    find('.il-toggle').addEventListener('click', () => { const panel=find('#log-panel'), open=panel.hidden; panel.hidden=!open; find('.il-toggle').setAttribute('aria-expanded',String(open)); find('.il-toggle').replaceChildren(document.createTextNode(`${open?'⌄':'›'}  推論 Log `),node('small',open?'（點擊收合）':'（點擊展開）')); if(open) initialize(); else expand(false); });
    find('input').addEventListener('input',()=>{pageSize=100;renderEvents();});
    find('select').addEventListener('change',()=>{pageSize=100;renderEvents();});
    find('.il-more').addEventListener('click',()=>{pageSize+=100;renderEvents();});
    find('[data-action=expand]').addEventListener('click',()=>expand(!root.classList.contains('il-expanded')));
    document.addEventListener('keydown',e=>{if(e.key==='Escape' && root.classList.contains('il-expanded')){expand(false);find('[data-action=expand]').focus();}});
    find('[data-action=download]').addEventListener('click',()=>{const url=URL.createObjectURL(new Blob([raw],{type:'text/plain;charset=utf-8'}));const a=node('a');a.href=url;a.download='inference-log.txt';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
    find('[data-action=copy]').addEventListener('click',async()=>{
        const previous=document.activeElement;
        try {
            try { if(!navigator.clipboard) throw new Error('fallback'); await navigator.clipboard.writeText(raw); }
            catch (_) { const area=node('textarea');area.value=raw;area.style.cssText='position:fixed;left:-9999px;top:0';root.append(area);try{area.select();if(!document.execCommand('copy'))throw new Error('copy');}finally{area.remove();previous.focus();} }
            find('.il-feedback').textContent='已複製完整原始紀錄';
        } catch (_) { find('.il-feedback').textContent='複製失敗，請使用下載或在原始 Log 選取文字。'; }
    });
})();
