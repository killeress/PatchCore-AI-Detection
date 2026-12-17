// Use integer calendar days, not elapsed local hours. Slot 2d+1 is the night
// shift starting on day d and finishing at 07:30 the following morning.
(function () {
    "use strict";

    const DAY = 86400000;
    const MAX_DAYS = 180;
    const API_DAYS = 62;
    const iso = (day) => new Date(day * DAY).toISOString().slice(0, 10);
    const shortDate = (day) => iso(day).slice(5).replace("-", "/");
    const dateLabel = (start, end) =>
        start === end ? shortDate(start) : shortDate(start) + "–" + shortDate(end);
    const grainFor = (start, end) => (end - start < 7 ? "shift" : end - start < 31 ? "day" : "week");

    function dayNumber(value) {
        if (typeof value !== "string" || !/^\d{4}-\d\d-\d\d$/.test(value)) return NaN;
        const day = Date.parse(value + "T00:00:00Z") / DAY;
        return Number.isInteger(day) && iso(day) === value ? day : NaN;
    }

    function slotOf(row) {
        if (row?.shift !== "day" && row?.shift !== "night") return NaN;
        return 2 * dayNumber(row.date) + Number(row.shift === "night");
    }

    function bucketsFor({ start, end, filter }, lastSlot) {
        const grain = grainFor(start, end);
        const buckets = [];
        const offset = grain === "week" ? 7 : 1;
        function append(slots) {
            if (!slots.length) return;
            const a = Math.floor(slots[0] / 2);
            const b = Math.floor(slots[slots.length - 1] / 2);
            const name = grain === "shift" ? (slots[0] % 2 ? " 晚班" : " 白班") : "";
            buckets.push({
                start: a,
                end: b,
                slots,
                label: dateLabel(a, b) + name,
                previous: dateLabel(a - offset, b - offset) + name,
                // A partial week compares against the same weekdays and shifts.
                prevSlots: slots.map((slot) => slot - offset * 2),
            });
        }
        for (let day = start; day <= end; ) {
            const weekday = new Date(day * DAY).getUTCDay();
            const until = grain === "week" ? Math.min(end, day + ((7 - weekday) % 7)) : day;
            const slots = [];
            for (let slot = 2 * day; slot <= Math.min(lastSlot, 2 * until + 1); slot++) {
                if (filter !== "both" && filter !== (slot % 2 ? "night" : "day")) continue;
                if (grain === "shift") append([slot]);
                else slots.push(slot);
            }
            append(slots);
            day = until + 1;
        }
        return buckets;
    }

    function createLines(lines) {
        const titles = lines.map((line) => String(line.line || line.id || "未設定線體"));
        return lines.map((line, i) => {
            const name = titles[i];
            const duplicate = titles.indexOf(name) !== titles.lastIndexOf(name);
            const label = duplicate ? name + " · " + (line.id || i + 1) : name;
            return {
                line,
                key: "line-" + i,
                label,
                records: new Map(),
                coverage: undefined,
                pending: false,
                error: "",
            };
        });
    }

    // Never turn a missing API response, an unknown numerator or a purged
    // shift into zero. An explicit total of zero still counts for volume.
    function acceptSeries(entry, payload, start, end, lastSlot) {
        if (!Array.isArray(payload?.shifts)) throw new Error("班報格式錯誤");
        if (payload.coverage_start === null) entry.coverage = Infinity;
        else if (Number.isInteger(slotOf(payload.coverage_start))) {
            entry.coverage = slotOf(payload.coverage_start);
        }
        for (const row of payload.shifts) {
            const slot = slotOf(row);
            if (!Number.isInteger(slot) || slot < start * 2 || slot > end * 2 + 1 || slot > lastSlot)
                continue;
            if (slot < entry.coverage) continue;
            const { total, aoi_ng_count: aoi, ng_count: ai } = row;
            if (![total, aoi, ai].every((n) => Number.isSafeInteger(n) && n >= 0 && n <= total)) continue;
            entry.records.set(slot, { total, aoi, ai });
        }
    }

    function summarize(entries, slots) {
        let total = 0,
            aoi = 0,
            ai = 0,
            count = 0,
            lines = 0;
        for (const entry of entries) {
            const before = count;
            for (const slot of slots) {
                const row = entry.records.get(slot);
                if (!row || slot < entry.coverage) continue;
                total += row.total;
                aoi += row.aoi;
                ai += row.ai;
                count++;
            }
            if (count > before) lines++;
        }
        return {
            total,
            aoiCount: aoi,
            aiCount: ai,
            count,
            lines,
            expected: entries.length * slots.length,
            aoi: total ? (100 * aoi) / total : null,
            ai: total ? (100 * ai) / total : null,
            qty: count ? total / count : null,
        };
    }

    function comparison(entries, bucket) {
        // A line joining or dropping out can produce a misleading change.
        for (const entry of entries) {
            for (let j = 0; j < bucket.slots.length; j++) {
                const present = (slot) => !(slot < entry.coverage) && entry.records.has(slot);
                if (present(bucket.slots[j]) !== present(bucket.prevSlots[j])) return null;
            }
        }
        return summarize(entries, bucket.prevSlots);
    }

    function report(entries, buckets) {
        const groups = new Map([["all", entries], ...entries.map((entry) => [entry.key, [entry]])]);
        const slots = buckets.flatMap((bucket) => bucket.slots);
        const series = {},
            averages = {};
        for (const [key, group] of groups) {
            series[key] = buckets.map((bucket) => summarize(group, bucket.slots));
            averages[key] = summarize(group, slots);
        }
        return { series, averages, groups };
    }

    // Reuse completed shifts while exploring and drilling into the same zone.
    // Fetch newest dates first, one request at a time per line.
    function missingRanges(entry, start, end, lastSlot) {
        const ranges = [];
        for (let day = end; day >= start; day--) {
            const known = (slot) => slot > lastSlot || slot < entry.coverage || entry.records.has(slot);
            if (known(2 * day) && known(2 * day + 1)) continue;
            const last = ranges[ranges.length - 1];
            if (last && last.start === day + 1 && last.end - day < API_DAYS) last.start = day;
            else ranges.push({ start: day, end: day });
        }
        return ranges;
    }

    async function requestSeries(base, range, timeoutMs, signal, probe) {
        const controller = new AbortController();
        const abort = () => controller.abort();
        signal.addEventListener("abort", abort, { once: true });
        const timer = setTimeout(abort, timeoutMs);
        try {
            const url = base + "api/shift_report/series?from=" + iso(range.start) + "&to=" + iso(range.end);
            const response = await fetch(url, {
                headers: { Accept: "application/json" },
                credentials: "omit",
                cache: "no-store",
                signal: controller.signal,
            });
            if (response.status === 404) throw new Error("未更新，請更新線體程式");
            if (!response.ok) throw new Error("查詢失敗 (HTTP " + response.status + ")");
            return await response.json();
        } catch (error) {
            if (signal.aborted) throw error;
            if (controller.signal.aborted) throw new Error("查詢逾時");
            // A legacy 404 without CORS also looks like a network failure.
            if (error instanceof TypeError) {
                const online = await probe(signal);
                throw new Error(online ? "未更新，請更新線體程式" : "離線無法查詢");
            }
            throw error;
        } finally {
            clearTimeout(timer);
            signal.removeEventListener("abort", abort);
        }
    }

    async function loadLine(entry, rangeToLoad, services, signal, onChange) {
        const { start, end, lastSlot } = rangeToLoad;
        const ranges = missingRanges(entry, start, end, lastSlot);
        entry.error = "";
        entry.pending = ranges.length > 0;
        if (!entry.pending) return;
        try {
            const base = services.deriveBaseUrl(entry.line.apiUrl);
            if (!base) throw new Error("離線無法查詢");
            for (const range of ranges) {
                if (signal.aborted || range.end * 2 + 1 < entry.coverage) break;
                const payload = await requestSeries(base, range, services.timeoutMs, signal, (abortSignal) =>
                    services.probeLineReachable(entry.line, abortSignal)
                );
                if (signal.aborted) return;
                acceptSeries(entry, payload, range.start, range.end, lastSlot);
                onChange();
            }
        } catch (error) {
            if (signal.aborted) return;
            entry.error = error.message || "查詢失敗";
            onChange();
        } finally {
            if (!signal.aborted) entry.pending = false;
        }
    }

    const api = {
        MAX_DAYS,
        iso,
        shortDate,
        dateLabel,
        dayNumber,
        slotOf,
        grainFor,
        bucketsFor,
        createLines,
        acceptSeries,
        summarize,
        comparison,
        report,
        missingRanges,
        loadLine,
    };
    if (typeof module !== "undefined" && module.exports) module.exports = api;
    else window.CAPITrendData = api;
})();
