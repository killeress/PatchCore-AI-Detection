const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../central_dashboard/app.js'), 'utf8');
const dayRange = '12/02 07:30 ~ 12/02 19:30';
const sample = {
    shiftName: '白班',
    timeRange: dayRange,
    shiftEndsAt: '2026-12-02T19:30:00+08:00',
    okCounts: {CAPI02: 53, CAPI03: 0},
};
const nextTick = () => new Promise(resolve => setImmediate(resolve));

function loadDashboard(protocol = 'http:') {
    const header = {hidden: true};
    const requests = [];
    let now = Date.parse('2026-12-02T13:00:00+08:00');
    let reply = {status: 200, payload: sample};
    class DashboardDate extends Date {
        constructor() { super(now); }
        static now() { return now; }
    }
    const context = {
        window: {location: {protocol}, setTimeout},
        document: {
            addEventListener() {},
            getElementById: id => id === 'overview-ric-rate-header' ? header : null,
        },
        Date: DashboardDate,
        AbortController,
        clearTimeout,
        async fetch(url) {
            requests.push(url);
            const {status, payload} = reply;
            return {ok: status === 200, status, json: async () => payload};
        },
    };
    vm.runInNewContext(source.replace(/\}\)\(\);\s*$/, `window.testApi = {
        lineStates, lineProcessZone, normalizeStatus, updateOverviewRicColumn,
        refreshOverviewRic, renderOverviewRicRate, updateClock,
        setView(zone, mode = "realtime") {
            activeProcessZone = zone;
            activeMode = mode;
            updateOverviewRicColumn();
        }
    };})();`), context);
    const app = context.window.testApi;

    function addLine(name, factory = 'MOD2', stats = {}) {
        const line = {line: name, factory};
        const rate = {};
        const cell = {hidden: true, querySelector: () => rate};
        const activity = {};
        const state = {
            line,
            processZone: app.lineProcessZone(line),
            status: 'online',
            data: app.normalizeStatus({stats: {
                ai_ng_count: 182, total_requests: 703,
                shift_name: '白班', time_range: dayRange, ...stats,
            }}),
            overviewRow: {
                querySelector: selector => selector === '.overview-ric-rate-cell' ? cell : activity,
            },
        };
        app.lineStates.set(`${factory}-${name}`, state);
        return {state, cell, rate};
    }

    return {
        ...app, header, requests, addLine,
        setReply: (payload, status = 200) => { reply = {payload, status}; },
        setNow: value => { now = Date.parse(value); },
    };
}

test('MOD2 CAPI shares one RIC query and uses exact counts including zero', async () => {
    const app = loadDashboard();
    const capi02 = app.addLine('CAPI02');
    const capi03 = app.addLine('CAPI03');
    const hm = app.addLine('HM');
    const aapi = app.addLine('AAPI01');

    app.updateOverviewRicColumn();
    await app.refreshOverviewRic();
    await nextTick();

    assert.deepEqual(app.requests, ['/api/central-dashboard/ric']);
    assert.equal(app.header.hidden, false);
    assert.equal(capi02.cell.hidden, false);
    assert.equal(capi02.rate.textContent, 'RIC 18.3%');
    assert.match(capi02.rate.title, /AI NG 182 − RIC 複判 OK 53.*總投入 703/);
    assert.equal(capi03.rate.textContent, 'RIC 25.9%');
    assert.equal(hm.rate.textContent, 'RIC —');
    assert.equal(aapi.cell.hidden, true);

    app.setView('aapi');
    await app.refreshOverviewRic();
    assert.equal(app.header.hidden, true);
    assert.equal(capi02.cell.hidden, true);
    app.setView('capi', 'history');
    await app.refreshOverviewRic();
    assert.equal(app.header.hidden, true);
    assert.equal(app.requests.length, 1);
});

test('RIC column stays hidden for MOD1, mixed factories and direct-file views', async () => {
    for (const [protocol, factories] of [
        ['http:', ['MOD1']],
        ['http:', ['MOD1', 'MOD2']],
        ['file:', ['MOD2']],
    ]) {
        const app = loadDashboard(protocol);
        for (const factory of factories) {
            app.addLine('CAPI02', factory);
        }
        app.updateOverviewRicColumn();
        await app.refreshOverviewRic();
        assert.equal(app.header.hidden, true);
        assert.equal(app.requests.length, 0);
    }
});

test('RIC displays a reason for missing, incompatible or unavailable data', async () => {
    const app = loadDashboard();
    const line = app.addLine('CAPI02');
    const emptyLine = app.addLine('CAPI03', 'MOD2', {total_requests: 0, ai_ng_count: 0});
    app.updateOverviewRicColumn();
    await nextTick();
    assert.equal(emptyLine.rate.textContent, 'RIC —');
    assert.match(emptyLine.rate.title, /投入為 0/);

    const readiness = [
        [{...sample, okCounts: {}}, 200, /缺少有效/],
        [{...sample, okCounts: {CAPI02: 183}}, 200, /超過當班 AI NG/],
        [{...sample, timeRange: '12/01 07:30 ~ 12/01 19:30'}, 200, /班次不同/],
        [{error: 'RIC API 查詢逾時'}, 504, /查詢逾時/],
    ];
    for (const [payload, status, title] of readiness) {
        app.setReply(payload, status);
        await app.refreshOverviewRic();
        assert.equal(line.rate.textContent, 'RIC —');
        assert.match(line.rate.title, title);
    }
});

test('the previous shift rate expires before the next line refresh', async () => {
    const app = loadDashboard();
    const line = app.addLine('CAPI02');
    app.updateOverviewRicColumn();
    await nextTick();
    assert.equal(line.rate.textContent, 'RIC 18.3%');

    app.setNow('2026-12-02T19:30:00+08:00');
    app.updateClock();

    assert.equal(line.rate.textContent, 'RIC —');
    assert.match(line.rate.title, /換班/);
});
