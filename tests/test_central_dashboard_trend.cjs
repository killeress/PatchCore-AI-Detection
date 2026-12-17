const test = require("node:test");
const assert = require("node:assert/strict");
const D = require("../central_dashboard/trend-data.js");

const start = D.dayNumber("2025-12-28");
const end = start + 179;
const lastSlot = 2 * end + 1;
const range = { start, end, lastSlot };
const shifts = (a, b, filter = "both", latest = lastSlot) =>
    D.bucketsFor({ start: a, end: b, filter }, latest);
const line = { line: "CAPI02", id: "L1", apiUrl: "http://line/api/status" };
const services = {
    deriveBaseUrl: () => "http://line/",
    probeLineReachable: async () => false,
    timeoutMs: 500,
};
function row(slot, total = 100, aoi = 5, ai = 2) {
    return {
        date: D.iso(Math.floor(slot / 2)),
        shift: slot % 2 ? "night" : "day",
        total,
        aoi_ng_count: aoi,
        ng_count: ai,
    };
}
function payload(a, b) {
    return {
        coverage_start: row(start * 2),
        shifts: Array.from({ length: 2 * (b - a + 1) }, (_, i) => row(a * 2 + i)),
    };
}
function load(entry, window = range, signal = new AbortController().signal, notify = () => {}) {
    return D.loadLine(entry, window, services, signal, notify);
}
function mockSeries(t, fn) {
    t.mock.method(globalThis, "fetch", async (url, options) => {
        const q = new URL(url).searchParams;
        return fn(D.dayNumber(q.get("from")), D.dayNumber(q.get("to")), options);
    });
}

test("calendar days span years, include leap days and reject invalid input", () => {
    assert.equal(D.iso(start + 4), "2026-01-01");
    assert.equal(D.iso(D.dayNumber("2024-02-28") + 1), "2024-02-29");
    assert.ok(Number.isNaN(D.dayNumber("2025-02-29")));
    assert.ok(Number.isNaN(D.dayNumber("")));
    assert.ok(Number.isNaN(D.slotOf({ date: "2025-12-28", shift: "x" })));
    for (const [days, grain] of [
        [7, "shift"],
        [8, "day"],
        [30, "day"],
        [31, "day"],
        [32, "week"],
        [90, "week"],
        [180, "week"],
    ]) {
        assert.equal(D.grainFor(start, start + days - 1), grain);
        const slots = shifts(start, start + days - 1).flatMap((b) => b.slots);
        assert.deepEqual(
            slots,
            Array.from({ length: days * 2 }, (_, i) => start * 2 + i)
        );
    }
});

test("weekly buckets run Monday to Sunday, preserve partial weeks and match prior shifts", () => {
    const weeks = shifts(start, end, "night", lastSlot - 1);
    assert.equal(weeks[0].label, "12/28");
    assert.equal(weeks[1].label, "12/29–01/04");
    assert.equal(weeks[1].slots.length, 7);
    assert.equal(weeks.at(-1).slots.at(-1), lastSlot - 2);
    for (const week of weeks) {
        assert.deepEqual(
            week.prevSlots,
            week.slots.map((slot) => slot - 14)
        );
        assert.ok(week.slots.every((x) => x % 2 === 1));
    }
    assert.equal(shifts(end, end, "night", lastSlot - 1).length, 0);
    assert.equal(shifts(end - 6, end, "both", lastSlot - 1).length, 13);
    const day = shifts(end - 29, end, "day").at(-1);
    assert.deepEqual(day.slots, [lastSlot - 1]);
    assert.deepEqual(day.prevSlots, [lastSlot - 3]);
});

test("overall and period rates use total NG divided by total input, including ERR in denominator", () => {
    const entries = D.createLines([line, { ...line, id: "L2" }, { line: "offline" }]);
    assert.notEqual(entries[0].label, entries[1].label);
    D.acceptSeries(
        entries[0],
        { shifts: [row(lastSlot - 1, 90, 9, 3), row(lastSlot, 0, 0, 0)] },
        end,
        end,
        lastSlot
    );
    D.acceptSeries(
        entries[1],
        { shifts: [row(lastSlot - 1, 10, 6, 2), row(lastSlot, 100, 1, 1)] },
        end,
        end,
        lastSlot
    );
    const { series, averages } = D.report(entries, shifts(end, end));
    assert.equal(series.all[0].aoi, 15);
    assert.equal(series.all[0].ai, 5);
    assert.equal(series.all[0].qty, 50);
    assert.deepEqual(averages.all, {
        total: 200,
        aoiCount: 16,
        aiCount: 6,
        count: 4,
        expected: 6,
        lines: 2,
        aoi: 8,
        ai: 3,
        qty: 50,
    });
    assert.equal(series["line-0"][1].aoi, null);
    assert.equal(series["line-0"][1].qty, 0);
    assert.equal(averages["line-2"].qty, null);
    assert.equal(averages["line-2"].ai, null);
    assert.equal(averages["line-0"].qty, 45);
});

test("coverage, invalid rows and duplicate slots never produce phantom zeroes or inflate totals", () => {
    const [entry, empty, old] = D.createLines([line, line, line]);
    const p = payload(end - 4, end);
    p.coverage_start = row(lastSlot - 5);
    p.shifts.push(
        row(lastSlot - 1, 88),
        row(lastSlot - 1, 88),
        row(lastSlot - 2, 9, 10),
        row(lastSlot - 1, null),
        row(lastSlot + 1)
    );
    D.acceptSeries(entry, p, end - 4, end, lastSlot - 1);
    D.acceptSeries(empty, { ...p, coverage_start: null }, end - 4, end, lastSlot);
    D.acceptSeries(old, { shifts: [row(lastSlot)] }, end, end, lastSlot);
    assert.equal(entry.records.size, 5);
    assert.equal(entry.records.get(lastSlot - 1).total, 88);
    assert.equal(entry.records.get(lastSlot - 2).total, 100);
    assert.equal(empty.records.size, 0);
    assert.equal(old.coverage, undefined);
    assert.equal(old.records.size, 1);
    assert.deepEqual(D.missingRanges(entry, start, end, lastSlot - 1), []);
    assert.throws(() => D.acceptSeries(entry, {}, start, end, lastSlot), /班報格式錯誤/);
});

test("prior period comparison requires matching lines and shifts", () => {
    const entries = D.createLines([line, line]);
    const b = shifts(end, end)[1];
    D.acceptSeries(entries[0], payload(end - 1, end), end - 1, end, lastSlot);
    D.acceptSeries(entries[1], payload(end, end), end, end, lastSlot);
    assert.equal(D.comparison(entries, b), null);
    D.acceptSeries(entries[1], payload(end - 1, end - 1), end - 1, end, lastSlot);
    assert.equal(D.comparison(entries, b).total, 200);
});

test("180 days load newest first in non-overlapping batches and a drill-down hits the cache", async (t) => {
    const [entry] = D.createLines([line]);
    const calls = [],
        progress = [];
    mockSeries(t, (a, b, { signal }) => {
        assert.equal(signal.aborted, false);
        calls.push([a, b]);
        return Response.json(payload(a, b));
    });
    await load(entry, range, undefined, () => progress.push(entry.records.size));
    await load(entry, { start: end - 10, end, lastSlot });
    assert.deepEqual(calls, [
        [end - 61, end],
        [end - 123, end - 62],
        [start, end - 124],
    ]);
    assert.deepEqual(progress, [124, 248, 360]);
    assert.equal(entry.error, "");
    assert.equal(entry.pending, false);
    entry.records.delete(lastSlot - 150);
    assert.deepEqual(D.missingRanges(entry, start, end, lastSlot), [{ start: end - 75, end: end - 75 }]);
});

test("stop fetching before coverage and retain recent data on failure in an older batch", async (t) => {
    const [limited, partial] = D.createLines([line, line]);
    let calls = 0;
    mockSeries(t, (a, b) => {
        calls++;
        if (calls === 1) return Response.json({ ...payload(a, b), coverage_start: row(lastSlot - 7) });
        if (calls === 2) return Response.json(payload(a, b));
        return new Response(null, { status: 503 });
    });
    await load(limited);
    assert.equal(calls, 1);
    assert.equal(limited.records.size, 8);
    await load(partial);
    assert.equal(partial.records.size, 124);
    assert.match(partial.error, /503/);
    assert.equal(calls, 3);
});

test("an aborted old request cannot populate the next query, even when a response is already in flight", async (t) => {
    const [entry] = D.createLines([line]);
    const controller = new AbortController();
    let release;
    mockSeries(
        t,
        (a, b) =>
            new Promise((resolve) => {
                release = () => resolve(Response.json(payload(a, b)));
            })
    );
    const previous = load(entry, range, controller.signal, () => assert.fail("stale render"));
    controller.abort();
    release();
    await previous;
    assert.equal(entry.records.size, 0);
    assert.equal(entry.error, "");
});

test("a missing endpoint, network error and timeout produce distinct states", async (t) => {
    const [entry] = D.createLines([line]);
    let n = 0;
    mockSeries(t, (a, b, { signal }) => {
        if (++n === 1) return new Response(null, { status: 404 });
        if (n === 2) throw new TypeError("offline");
        return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
    });
    await load(entry);
    assert.match(entry.error, /未更新/);
    await load(entry);
    assert.match(entry.error, /離線/);
    await D.loadLine(entry, range, { ...services, timeoutMs: 10 }, new AbortController().signal, () => {});
    assert.match(entry.error, /逾時/);
    assert.equal(entry.pending, false);
});
