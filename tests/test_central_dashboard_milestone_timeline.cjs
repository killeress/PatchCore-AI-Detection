const {test} = require('node:test');
const assert = require('node:assert/strict');
const {buildReport, calendarAxis, resolveFirstInference} = require('../central_dashboard/milestone-timeline.js');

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

test('AAPI uses the earliest station record after excluding CAPI13', () => {
    const capi13 = {
        machine_no: ' Capi13 ',
        first_request_time: '2026-07-14 10:41:20.916',
        last_request_time: '2026-07-15 11:14:04.684',
    };
    const payload = {
        first_request_time: capi13.first_request_time,
        by_machine: [
            {machine_no: 'AAPI2412', first_request_time: '2026-11-17 08:08:31.382', last_request_time: '2026-12-03 02:58:23.878'},
            {machine_no: 'AAPI2422', first_request_time: '2026-11-17 08:08:31.352', last_request_time: '2026-12-03 02:57:12.871'},
            capi13,
        ],
    };
    for (const name of ['AAPI0703', 'AAPI2412']) {
        assert.deepEqual(
            resolveFirstInference(payload, {line: name, factory: 'MOD2'}),
            {time: '2026-11-17 08:08:31.352'},
        );
    }
    assert.deepEqual(
        resolveFirstInference({...payload, by_machine: [capi13]}, {line: 'AAPI0703', factory: 'MOD2'}),
        {message: '尚無推論紀錄'},
    );
    assert.deepEqual(
        resolveFirstInference(payload, {line: 'CAPI13', factory: 'MOD2'}),
        {time: capi13.first_request_time},
    );
});

test('CAPI filters cloned mother-machine records by exact and safe prefix machine_no', () => {
    const clonedPayload = {
        first_request_time: '2026-07-14 10:41:20.916',
        by_machine: [
            {machine_no: 'CAPI0703', first_request_time: '2026-11-20 09:15:00.250', last_request_time: '2026-12-01 18:00:00.000', count: 320},
            {machine_no: 'CAPI0503', first_request_time: '2026-07-14 10:41:20.916', last_request_time: '2026-11-10 17:00:00.000', count: 9000},
        ],
    };
    assert.deepEqual(
        resolveFirstInference(clonedPayload, {line: 'CAPI0703', factory: 'MOD2'}),
        {time: '2026-11-20 09:15:00.250'},
    );

    // Line prefix matches multiple machines of the same line while excluding cloned source.
    const multiMachine = {
        first_request_time: '2026-07-02 08:00:00.000',
        by_machine: [
            {machine_no: 'CAPI1403', first_request_time: '2026-09-12 08:00:00.000', last_request_time: '2026-12-01 12:00:00.000', count: 500},
            {machine_no: 'CAPI1401', first_request_time: '2026-09-10 08:00:00.000', last_request_time: '2026-12-01 11:00:00.000', count: 400},
            {machine_no: 'CAPI0301', first_request_time: '2026-07-02 08:00:00.000', last_request_time: '2026-09-01 12:00:00.000', count: 2000},
        ],
    };
    assert.deepEqual(
        resolveFirstInference(multiMachine, {line: 'CAPI14', factory: 'MOD2'}),
        {time: '2026-09-10 08:00:00.000'},
    );

    // Single-digit line CAPI1 must not match CAPI12.
    const singleDigit = {
        first_request_time: '2026-07-02 08:00:00.000',
        by_machine: [
            {machine_no: 'CAPI1', first_request_time: '2026-11-01 08:00:00.000', last_request_time: '2026-12-01 12:00:00.000', count: 100},
            {machine_no: 'CAPI12', first_request_time: '2026-07-02 08:00:00.000', last_request_time: '2026-10-15 12:00:00.000', count: 800},
        ],
    };
    assert.deepEqual(
        resolveFirstInference(singleDigit, {line: 'CAPI1', factory: 'MOD2'}),
        {time: '2026-11-01 08:00:00.000'},
    );
});

test('resolveFirstInference handles reverse prefix, HM tags, unstarted clones, active fallback, and legacy API', () => {
    // Reverse prefix: line CAPI0703 matching shorter machine_no CAPI07.
    assert.deepEqual(
        resolveFirstInference({
            first_request_time: '2026-07-14 10:41:20.916',
            by_machine: [
                {machine_no: 'CAPI07', first_request_time: '2026-10-15 08:00:00.000', last_request_time: '2026-12-01 10:00:00.000', count: 50},
                {machine_no: 'CAPI05', first_request_time: '2026-07-14 10:41:20.916', last_request_time: '2026-10-01 10:00:00.000', count: 500},
            ],
        }, {line: 'CAPI0703', factory: 'MOD2'}),
        {time: '2026-10-15 08:00:00.000'},
    );

    // Pure alphabetic tag HM matching CAPI07HM-P4 while ignoring cloned CAPI03.
    assert.deepEqual(
        resolveFirstInference({
            first_request_time: '2026-07-02 08:00:00.000',
            by_machine: [
                {machine_no: 'CAPI07HM-P4', first_request_time: '2026-09-05 09:00:00.000', last_request_time: '2026-12-01 10:00:00.000', count: 200},
                {machine_no: 'CAPI03', first_request_time: '2026-07-02 08:00:00.000', last_request_time: '2026-08-20 10:00:00.000', count: 900},
            ],
        }, {line: 'HM', factory: 'MOD2'}),
        {time: '2026-09-05 09:00:00.000'},
    );

    // Fresh clone that has not received its own machine_no yet must not show mother-machine date.
    const unstartedClone = resolveFirstInference({
        first_request_time: '2026-07-14 10:41:20.916',
        by_machine: [
            {machine_no: 'CAPI0503', first_request_time: '2026-07-14 10:41:20.916', last_request_time: '2026-11-18 17:00:00.000', count: 9000},
        ],
    }, {line: 'CAPI0803', factory: 'MOD2'});
    assert.equal(unstartedClone.time, undefined);
    assert.match(unstartedClone.message, /CAPI0503/);

    // Unrelated line alias falls back to active machines within 7-day window and ignores test/manual entries.
    assert.deepEqual(
        resolveFirstInference({
            first_request_time: '2026-07-14 10:41:20.916',
            by_machine: [
                {machine_no: '手動資料夾', first_request_time: '2026-07-01 08:00:00.000', last_request_time: '2026-12-01 10:00:00.000', count: 5},
                {machine_no: 'EQ_NEW', first_request_time: '2026-10-15 08:00:00.000', last_request_time: '2026-12-01 09:00:00.000', count: 300},
                {machine_no: 'EQ_OLD', first_request_time: '2026-07-14 10:41:20.916', last_request_time: '2026-10-01 18:00:00.000', count: 1000},
            ],
        }, {line: '一號測試機', factory: 'MOD2'}),
        {time: '2026-10-15 08:00:00.000'},
    );

    // Legacy station without by_machine continues to work.
    assert.deepEqual(
        resolveFirstInference({first_request_time: '2026-07-14 10:41:20.916'}, {line: 'AAPI0703'}),
        {time: '2026-07-14 10:41:20.916'},
    );
    assert.deepEqual(
        resolveFirstInference({first_request_time: null, by_machine: []}, {line: 'AAPI0703'}),
        {message: '尚無推論紀錄'},
    );
});
