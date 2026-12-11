const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const template = fs.readFileSync(require.resolve('../templates/ric_report.html'), 'utf8');
const tabCode = template.slice(template.indexOf('function switchTopTab('), template.indexOf('const mesReportTab ='));
const initStart = template.indexOf('const initialParams =');
const initCode = template.slice(initStart, template.indexOf('</script>', initStart));
const settle = () => new Promise(resolve => setImmediate(resolve));

async function openReport(t, seconds, start = '2026-12-11T09:00:00') {
    const now = Date.parse(start); // Production days use browser-local time.
    t.mock.timers.enable({apis: ['Date', 'setInterval', 'setTimeout'], now});
    const elements = new Map(), requests = [];
    const getElementById = id => {
        if (!elements.has(id)) elements.set(id, {id, value: '', dataset: {}, style: {}, getContext() { return {}; }});
        return elements.get(id);
    };
    const countdown = getElementById('inf_refreshCountdown');
    Object.assign(countdown, {hidden: true, dataset: {seconds: String(seconds)}});
    const document = Object.assign(new EventTarget(), {hidden: false, getElementById, querySelectorAll: () => []});
    const payload = {
        success: true, summary: {total: 8, ai_ng: 0, aoi_ng: 0, ai_revival: 0, err_count: 0},
        daily_trend: [], by_machine: [], by_model: [], err_types: [], cross_matrix: {},
    };
    let nextResponse;
    const context = {
        document, URLSearchParams, AbortController, Date, setInterval, clearInterval, setTimeout, clearTimeout,
        location: {search: seconds ? '?auto_refresh=' + seconds : ''},
        performance: {now: () => Date.now() - now},
        Chart: class { destroy() {} },
        async fetch(url) {
            requests.push(new URL(url, 'http://localhost'));
            if (nextResponse) {
                const response = nextResponse;
                nextResponse = null;
                return response;
            }
            return {ok: true, json: async () => payload};
        },
    };
    context.window = context;
    const app = vm.runInNewContext(tabCode + '\n' + initCode + '\n({inferenceTab, switchTopTab})', context);
    await settle();
    assert.equal(requests.length, 1, 'opens the inference statistics once');
    assert.equal(requests[0].pathname, '/api/ric/inference-stats');
    assert.match(getElementById('inf_statsGrid').innerHTML, />8</);
    return {
        ...app, requests, countdown, getElementById,
        setHidden(hidden) {
            document.hidden = hidden;
            document.dispatchEvent(new Event('visibilitychange'));
        },
        delayNextResponse() {
            let reply;
            nextResponse = new Promise(resolve => { reply = resolve; });
            return () => reply({ok: true, json: async () => ({...payload, summary: {...payload.summary, total: 999}})});
        },
        async advance(seconds) {
            for (let i = 0; i < seconds; i++) t.mock.timers.tick(1000);
            await settle();
        },
        lastQuery: () => Object.fromEntries(requests.at(-1).searchParams),
    };
}

test('without auto_refresh the inference report only makes its initial request', async t => {
    const report = await openReport(t, 0);
    await report.advance(3601);
    assert.equal(report.requests.length, 1);
    assert.equal(report.countdown.hidden, true);
});

test('updates on the configured interval and pauses while another report tab is active', async t => {
    const report = await openReport(t, 60);
    await report.advance(59);
    assert.equal(report.requests.length, 1);
    assert.equal(report.countdown.hidden, false);
    await report.advance(1);
    assert.equal(report.requests.length, 2);
    report.switchTopTab('ric');
    await report.advance(120);
    assert.equal(report.requests.length, 2);
    report.switchTopTab('inference');
    await settle();
    const resumed = report.requests.length;
    await report.advance(60);
    assert.equal(report.requests.length, resumed + 1);
});

test('refresh reuses the submitted dates and leaves unsubmitted input untouched', async t => {
    const report = await openReport(t, 60);
    const start = report.getElementById('inf_startDate'), end = report.getElementById('inf_endDate');
    start.value = '2026-12-02';
    end.value = '2026-12-04';
    report.inferenceTab.customFilter();
    await settle();
    end.value = '2026-12-08';
    await report.advance(60);
    assert.equal(report.requests.length, 3);
    assert.deepEqual(report.lastQuery(), {start_date: '2026-12-02', end_date: '2026-12-04'});
    assert.equal(end.value, '2026-12-08');
    assert.match(report.getElementById('inf_crossMatrix').innerHTML, /end_date=2026-12-04/);
});

test('today rolls forward when the production date changes at 07:30', async t => {
    const report = await openReport(t, 60, '2026-12-11T07:29:40');
    assert.deepEqual(report.lastQuery(), {start_date: '2026-12-10', end_date: '2026-12-10'});
    await report.advance(60);
    assert.equal(report.requests.length, 2);
    assert.deepEqual(report.lastQuery(), {start_date: '2026-12-11', end_date: '2026-12-11'});
    assert.equal(report.getElementById('inf_startDate').value, '2026-12-11');
});

test('a background browser tab does not poll the station', async t => {
    const report = await openReport(t, 60);
    report.setHidden(true);
    await report.advance(120);
    assert.equal(report.requests.length, 1);
    report.setHidden(false);
    await settle();
    await report.advance(60);
    assert.ok(report.requests.length >= 2);
});

test('a slow refresh cannot overwrite a newer manual query', async t => {
    const report = await openReport(t, 60);
    const completeSlowRefresh = report.delayNextResponse();
    await report.advance(60);
    assert.equal(report.requests.length, 2);
    await report.advance(60);
    assert.equal(report.requests.length, 2, 'does not start a second outstanding refresh');
    report.inferenceTab.quickFilter('all');
    await settle();
    assert.equal(report.requests.length, 3);
    completeSlowRefresh();
    await settle();
    assert.match(report.getElementById('inf_statsGrid').innerHTML, />8</);
    assert.doesNotMatch(report.getElementById('inf_crossMatrix').innerHTML, /start_date=/);
});
