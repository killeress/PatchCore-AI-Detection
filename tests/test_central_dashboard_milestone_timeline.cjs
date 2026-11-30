const {test} = require('node:test');
const assert = require('node:assert/strict');
const {buildReport, calendarAxis} = require('../central_dashboard/milestone-timeline.js');

function station(name, device, testTime, productionDate) {
    return {line: {line: name, factory: 'MOD2'}, device, process: name.startsWith('AAPI') ? 'AAPI' : 'CAPI',
        testTime, productionDate};
}

test('a single known event keeps its own date and undated stations only affect coverage', () => {
    const report = buildReport([
        station('AAPI03', 'pc1', '', '2026-11-26'),
        station('HM', 'pc2', '2026-10-01 23:59:59.999', ''),
        station('HM', 'pc3', '', ''),
        station('CAPI07', 'pc4', '', '2026-02-30'),
    ], 'MOD2', 0);
    assert.equal(report.total, 4);
    assert.equal(report.tests, 1);
    assert.equal(report.launches, 1);
    assert.deepEqual(report.rows.map(row => row.name), ['AAPI03', 'HM']);
    assert.equal(report.rows[0].test, null);
    assert.equal(report.rows[1].live, null);
    assert.equal(report.rows[1].testTime, '2026-10-01 23:59:59.999');
    assert.match(report.rows[1].context, /pc2/);
    assert.match(report.subtitle, /2026\/10\/01 — 2026\/11\/26/);
    assert.match(report.subtitle, /2 \/ 4/);
});

test('same-day events share one position and a one-day report has a nonzero axis', () => {
    const report = buildReport([station('CAPI01', 'pc1', '2026-02-28 23:59:59.999', '2026-02-28')], '', 0);
    assert.equal(report.rows[0].test, report.rows[0].live);
    assert.equal(report.tests, 1);
    assert.equal(report.launches, 1);
    const axis = calendarAxis(report.first, report.last);
    assert.ok(axis.min < report.first && axis.max > report.last);
    assert.ok(axis.ticks.includes(report.first));
    assert.doesNotMatch(report.subtitle, /—/);
});

test('multi-month and cross-year axes use real calendar boundaries and proportional distances', () => {
    const report = buildReport([
        station('AAPI01', 'pc1', '2023-12-29 09:00:00', '2024-04-05'),
    ], '', 0);
    const axis = calendarAxis(report.first, report.last);
    const isoTicks = axis.ticks.map(day => new Date(day * 86400000).toISOString().slice(0, 10));
    assert.ok(axis.monthly);
    assert.deepEqual(isoTicks, ['2024-01-01', '2024-02-01', '2024-03-01', '2024-04-01']);
    assert.equal(axis.ticks[2] - axis.ticks[1], 29);
    assert.equal(report.rows[0].live - report.rows[0].test, 98);
});
