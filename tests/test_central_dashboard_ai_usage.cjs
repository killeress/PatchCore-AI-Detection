const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const dashboard = fs.readFileSync(require.resolve('../central_dashboard/app.js'), 'utf8');

function element() {
    return {
        children: [], listeners: {},
        addEventListener(name, fn) { this.listeners[name] = fn; },
        appendChild(child) { this.children.push(child); return child; },
        insertRow() { return this.appendChild(element()); },
        insertCell() { return this.appendChild(element()); },
        replaceChildren() { this.children = []; },
        showModal() { this.open = true; },
        close() { this.open = false; this.listeners.close?.(); }
    };
}

async function setup({admin = true, signedIn = true, protocol = 'http:'} = {}) {
    const elements = new Map();
    function byId(id) {
        if (!elements.has(id)) elements.set(id, element());
        return elements.get(id);
    }
    const lines = [
        {id: '03', apiUrl: 'http://pc03/api/status'},
        {id: '03-alias', apiUrl: 'http://pc03:80/api/status'},
        {id: '04', apiUrl: 'http://pc04/api/status'},
        {id: 'old', apiUrl: 'http://old/api/status'},
        {id: 'disabled', apiUrl: 'http://disabled/api/status', enabled: false}
    ];
    const totals = new Map([['pc03', 3], ['pc04', 0]]);
    const requests = [];
    const session = {admin, signedIn};
    const context = {
        window: {CAPI_DASHBOARD_CONFIG: {lines}, setTimeout, addEventListener() {},
                 location: {origin: 'http://pc03', protocol}}, URL, AbortController, clearTimeout,
        document: {addEventListener() {}, getElementById: byId, createElement: element},
        async fetch(url, options) {
            requests.push({url, credentials: options.credentials});
            assert.ok(url.startsWith('/') && !url.startsWith('//'));
            if (url === '/api/settings/me') return {ok: session.signedIn, json: async () => ({user: {can_manage_accounts: session.admin}})};
            if (!session.signedIn || !session.admin) return {status: session.signedIn ? 403 : 401, ok: false};
            const hostname = url === '/api/ai-usage/summary' ? 'pc03' :
                {'04': 'pc04', old: 'old'}[new URL(url, 'http://pc03').searchParams.get('lineId')];
            if (!totals.has(hostname)) throw new Error('offline');
            const feedback = hostname === 'pc03' ? {feedback_total: 2, feedback_needs_improvement: 1} : {};
            return {ok: true, json: async () => ({hostname, total: totals.get(hostname), ...feedback})};
        }
    };
    byId('ai-usage-open').hidden = true;
    await vm.runInNewContext(dashboard.replace(/\}\)\(\);\s*$/, 'return initializeAiUsage();})();'), context);
    return {byId, requests, session, totals};
}

test('admins read distinct local and remote station counts through authenticated same-origin requests', async () => {
    const {byId, requests, totals} = await setup();
    assert.equal(byId('ai-usage-open').hidden, false);
    await byId('ai-usage-open').listeners.click();
    assert.equal(byId('ai-usage-count').textContent, '已回報 2 / 3 站，共 3 次呼叫。');
    const rows = byId('ai-usage-rows').children;
    assert.equal(rows[0].children[0].textContent, '03、03-alias');
    assert.equal(rows[0].children[3].textContent, '2');
    assert.equal(rows[0].children[4].textContent, '1');
    assert.equal(rows[0].children[5].children[0].href, 'http://pc03/ai-usage');
    assert.equal(rows[1].children[2].textContent, '0');
    assert.equal(rows[1].children[3].textContent, '—');
    assert.equal(rows[1].children[4].textContent, '—');
    assert.match(rows[2].children[2].textContent, /無法取得/);
    assert.deepEqual(requests.map(r => r.url), ['/api/settings/me', '/api/ai-usage/summary',
        '/api/central-dashboard/ai-usage?lineId=04', '/api/central-dashboard/ai-usage?lineId=old']);
    assert.ok(requests.every(r => r.credentials === 'same-origin'));

    totals.clear();
    await byId('ai-usage-refresh').listeners.click();
    assert.equal(byId('ai-usage-count').textContent, '尚未取得 3 個站點的呼叫次數。');
});

test('guest, ordinary account and portable file cannot display or request usage', async () => {
    const html = fs.readFileSync(require.resolve('../central_dashboard/index.html'), 'utf8');
    assert.match(html, /<button[^>]*id="ai-usage-open"[^>]*\bhidden\b/);
    for (const settings of [{signedIn: false}, {admin: false}, {protocol: 'file:'}]) {
        const {byId, requests} = await setup(settings);
        assert.equal(byId('ai-usage-open').hidden, true);
        await byId('ai-usage-open').listeners.click?.();
        assert.ok(!byId('ai-usage-dialog').open);
        assert.ok(requests.every(r => r.url === '/api/settings/me'));
    }
});

test('a denied refresh clears previously displayed admin counts and links', async () => {
    for (const signedIn of [true, false]) {
        const {byId, session} = await setup();
        await byId('ai-usage-open').listeners.click();
        assert.equal(byId('ai-usage-rows').children.length, 3);
        session.signedIn = signedIn;
        session.admin = false;
        await byId('ai-usage-refresh').listeners.click();
        assert.equal(byId('ai-usage-open').hidden, true);
        assert.equal(byId('ai-usage-dialog').open, false);
        assert.equal(byId('ai-usage-rows').children.length, 0);
        assert.equal(byId('ai-usage-count').textContent, '');
    }
});
