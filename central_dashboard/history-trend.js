// Shared time selection for the three metrics and the per-line comparison.
(function () {
    "use strict";
    const D = window.CAPITrendData;
    const { dayNumber, iso, grainFor } = D;
    const keys = ["aoi", "ai", "qty"];
    const shiftLabel = (i) => (i % 2 === 0 ? "白班" : "晚班");
    const grainLabel = (g) => ({ shift: "每班", day: "每日", week: "每週" })[g];
    const color = (k) => "var(--" + k + ")";
    const unit = (k) => (k === "qty" ? " 片" : "%");
    const fmt = (v, k) => (v == null ? "—" : val(v, k) + unit(k));
    const closeIcon =
        '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M8 3v5H3m9-5v5h5M8 17v-5H3m9 0h5m-5 0v5"/></svg>';
    const openIcon =
        '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 8V3h5m4 0h5v5M3 12v5h5m4 0h5v-5"/></svg>';
    const arrow = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="m8 5 5 5-5 5"/></svg>';
    const setPressed = (el, b) => el.setAttribute("aria-pressed", String(b));
    const quantity = new Intl.NumberFormat("zh-TW", { maximumFractionDigits: 1 });
    const number = (n) => quantity.format(n);
    const val = (v, k) => (v == null ? "—" : k === "qty" ? number(v) : v.toFixed(2));
    const fullDate = (day) => iso(day).replaceAll("-", "/");

    // Preserve visible variation in the rate charts, but keep the volume baseline at zero.
    function domain(k, values) {
        const samples = values.filter((v) => v != null);
        if (!samples.length) return [0, 1];
        const high = Math.max(...samples);
        if (k === "qty") {
            const step = 10 ** Math.floor(Math.log10(Math.max(high, 1)));
            return [0, Math.max(1, (Math.ceil((high / step) * 2) / 2) * step)];
        }
        const low = Math.min(...samples);
        const pad = Math.max(0.02, (high - low) * 0.09);
        const spacing = 10 ** Math.floor(Math.log10(pad));
        return [
            Math.max(0, Math.floor((low - pad) / spacing) * spacing),
            Math.min(100, Math.ceil((high + pad) / spacing) * spacing),
        ];
    }

    function create(root, services) {
        const find = (s) => root.querySelector(s);
        const all = (s) => Array.from(root.querySelectorAll(s));
        const panel = find(".trend-panel");
        const form = find(".trend-calendar"),
            from = find("#trend-from"),
            to = find("#trend-to");
        const custom = find(".trend-custom"),
            zoom = find(".trend-zoom"),
            invalid = find(".trend-invalid");
        const select = find(".trend-line select");
        const chooseLine = find(".trend-line");
        const strips = find(".trend-strips");
        const overview = find(".trend-overview");
        const matrix = find(".trend-matrix");
        const axis = find(".trend-axis");
        const context = find(".trend-context");
        const now = find(".trend-now");
        const previous = find(".trend-previous");
        const period = find(".trend-period");
        const prevButton = find('[data-delta="-1"]');
        const nextButton = find('[data-delta="1"]');

        const status = find(".trend-status"),
            issues = find("#trend-issues"),
            empty = find("#trend-empty");
        const state = {
            mode: "all",
            line: "",
            filter: "both",
            preset: 90,
            anchor: null,
            index: -1,
            parent: null,
            solo: null,
            period: false,
            sort: null,
            asc: false,
        };
        let entries = [],
            names = [],
            buckets = [],
            grain,
            zoneName;
        let points, averages, groups, scales;
        let graphs = [],
            minis = [],
            hover = null;
        let controller,
            animation = 0,
            firstDay,
            lastDay,
            lastSlot,
            yesterday;
        const rowKey = () => (state.mode === "line" ? state.line : "all");
        const periodMode = () => state.mode === "matrix" && state.period;
        const stamp = (i) => buckets[i]?.label || "—";
        const lineName = (key) => (key === "all" ? "全線平均" : groups.get(key)[0].label);
        function metric(k, isAll = false) {
            if (k === "aoi") return "AOI 排片率";
            if (k === "ai") return "AI 排片率";
            if (grain === "shift") return isAll ? "每線平均投入" : "當班投入量";
            return isAll ? "每線每班投入" : "平均每班投入";
        }

        function updateClock() {
            const { today, latest } = services.clock();
            yesterday = dayNumber(today) - 1;
            lastSlot = D.slotOf(latest);
            lastDay = Math.floor(lastSlot / 2);
            firstDay = yesterday + 1 - D.MAX_DAYS;
            from.min = to.min = iso(firstDay);
            from.max = to.max = iso(lastDay);
            find(".trend-limits").textContent =
                fullDate(firstDay) + " – " + fullDate(lastDay) + "，最多 " + D.MAX_DAYS + " 天";
        }
        function rangeMessage() {
            const a = dayNumber(from.value),
                b = dayNumber(to.value);
            find(".trend-span").textContent = "";
            if (!Number.isInteger(a) || !Number.isInteger(b)) return "請填寫完整的起訖日期。";
            if (a > b) return "起始日期不可晚於結束日期。";
            if (a < firstDay || b > lastDay) return "請選擇可查詢範圍內的日期。";
            if (b - a >= D.MAX_DAYS) return "查詢期間不可超過 " + D.MAX_DAYS + " 天。";
            find(".trend-span").textContent = b - a + 1 + " 天 · " + grainLabel(grainFor(a, b));
            return "";
        }
        function showCalendar(on) {
            form.hidden = !on;
            custom.setAttribute("aria-expanded", String(on));
            invalid.hidden = true;
            if (on) {
                updateClock();
                from.value = iso(state.start);
                to.value = iso(state.end);
                rangeMessage();
                from.focus({ preventScroll: true });
            }
        }

        function setRange(start, end, preset = 0, parent = null) {
            showCalendar(false);
            Object.assign(state, { start, end, preset, parent, period: false, anchor: null });
            query();
        }
        function updateRange() {
            const { start, end, parent, preset } = state;
            const n = end - start + 1;
            find(".trend-dates").textContent = fullDate(start) + (start === end ? "" : " – " + fullDate(end));
            all("[data-days]").forEach((b) => setPressed(b, Number(b.dataset.days) === preset));
            setPressed(custom, !preset);
            find(".trend-grain").textContent =
                n + " 天 · " + grainLabel(grain) + (grain === "week" ? "（週一至週日）" : "");
            zoom.hidden = !parent && (grain === "shift" || periodMode() || !buckets.length);
            zoom.textContent = parent ? "← 返回 " + (parent.end - parent.start + 1) + " 天" : "查看班次 ›";
            const navName = grain === "shift" ? "班" : grain === "day" ? "天" : "週";
            prevButton.setAttribute("aria-label", "上一" + navName);
            nextButton.setAttribute("aria-label", "下一" + navName);
            find(".trend-step").setAttribute("aria-label", "選擇" + grainLabel(grain) + "資料");
        }

        function regroup() {
            grain = grainFor(state.start, state.end);
            buckets = D.bucketsFor(state, lastSlot);
            ({ series: points, averages, groups } = D.report(entries, buckets));
            state.index = buckets.findIndex((b) => b.slots.includes(state.anchor));
            if (state.index < 0) {
                const day = Math.floor(state.anchor / 2);
                state.index = buckets.findIndex((b) => b.start <= day && b.end >= day);
            }
            if (state.index < 0) state.index = buckets.length - 1;
            if (state.index >= 0) state.anchor = anchorFor(state.index);
        }
        function anchorFor(idx) {
            const slots = buckets[idx].slots;
            return slots.includes(state.anchor) ? state.anchor : slots[slots.length - 1];
        }

        function query() {
            close();
            controller = new AbortController();
            const { signal } = controller;
            const offset = grainFor(state.start, state.end) === "week" ? 7 : 1;
            const range = { start: Math.max(firstDay, state.start - offset), end: state.end, lastSlot };
            function changed() {
                if (signal.aborted || animation) return;
                animation = requestAnimationFrame(() => {
                    animation = 0;
                    if (!signal.aborted) render();
                });
            }
            for (const entry of entries) {
                D.loadLine(entry, range, services, signal, changed);
            }
            render();
        }
        function close() {
            controller?.abort();
            cancelAnimationFrame(animation);
            animation = 0;
        }
        function open(lines, zone) {
            updateClock();
            showCalendar(false);
            const changed = zoneName !== zone.toUpperCase();
            zoneName = zone.toUpperCase();
            find(".trend-zone").textContent = zoneName;
            entries = D.createLines(lines);
            names = entries.map((e) => e.key);
            select.replaceChildren(...entries.map((e) => new Option(e.label, e.key)));
            if (changed || !names.includes(state.line)) state.line = names[0] || "";
            if (!state.line) state.mode = "all";
            if (state.preset || state.end < firstDay) {
                const n = state.preset || 90;
                setRange(yesterday - n + 1, yesterday, n);
            } else {
                state.start = Math.max(firstDay, state.start);
                if (state.parent?.start < firstDay) state.parent = null;
                query();
            }
        }
        function updateStatus() {
            const pending = entries.filter((e) => e.pending).length;
            const { count, expected, lines } = averages.all;
            if (pending)
                status.textContent =
                    "查詢中 · " + (entries.length - pending) + " / " + entries.length + " 線";
            else if (!count) status.textContent = "尚無資料";
            else status.textContent = count < expected ? "部分資料" : "查詢完成";
            status.dataset.incomplete = String(!pending && count < expected);
            const notes = [];
            let legacy = 0;
            for (const e of entries) {
                const summary = averages[e.key];
                if (e.error) notes.push(e.label + " · " + e.error);
                else if (e.pending || !buckets.length) continue;
                else if (e.coverage === Infinity) notes.push(e.label + " · 無保留資料");
                else if (summary.count < summary.expected) {
                    const limit =
                        e.coverage > buckets[0].slots[0]
                            ? "最早可用 " +
                              fullDate(Math.floor(e.coverage / 2)) +
                              " " +
                              shiftLabel(e.coverage)
                            : "班報不完整";
                    notes.push(
                        e.label + " · " + limit + "（" + summary.count + " / " + summary.expected + " 班）"
                    );
                }
                if (!e.error && e.coverage === undefined) legacy++;
            }
            if (legacy) notes.push(legacy + " 條線未提供保留範圍，已清理的班次可能回報為零投入。");
            issues.replaceChildren(
                ...notes.map((note) => {
                    const item = document.createElement("li");
                    item.textContent = note;
                    return item;
                })
            );
            issues.hidden = !notes.length;
            const badge = find(".trend-count");
            badge.textContent =
                lines === entries.length
                    ? "全部 " + lines + " 線"
                    : "有資料 " + lines + " / " + entries.length + " 線";
            badge.hidden = state.mode === "line";
            const selected = averages[rowKey()];
            empty.hidden = !!selected.count;
            if (!selected.count && count && state.mode === "line") {
                const entry = groups.get(state.line)[0];
                empty.textContent =
                    entry.label + (entry.pending ? " 正在讀取班報…" : " 在這段期間沒有可用的班報。");
                return;
            }
            if (!entries.length) empty.textContent = "此區域尚未設定線體。";
            else if (!buckets.length) empty.textContent = "所選班別尚未結束。";
            else empty.textContent = pending ? "正在讀取各線體的班報…" : "這段期間沒有可用的班報。";
        }

        function svg(w, h, content, name = "") {
            return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img" aria-label="${name}">${content}</svg>`;
        }
        const dashAttr = (dash) => (dash ? ` stroke-dasharray="${dash}"` : "");
        const rule = (x1, y1, x2, y2, stroke, width = 1, dash = "") =>
            `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${width}"${dashAttr(dash)}/>`;
        const rect = (x, y, w, h, fill, r = 0) =>
            `<rect x="${x}" y="${y}" width="${w}" height="${Math.max(0, h)}" rx="${r}" fill="${fill}"/>`;
        const dot = (x, y, r, fill, stroke = "none", width = 0) =>
            `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"/>`;
        const label = (x, y, text, anchor = "middle", cls = "") =>
            `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${text}</text>`;
        function curve(values, x, y, ink, sw, dash = "") {
            let pen = false,
                d = "";
            values.forEach((v, j) => {
                if (v == null) {
                    pen = false;
                    return;
                }
                d += (pen ? "L" : "M") + x(j).toFixed(2) + " " + y(v).toFixed(2);
                pen = true;
            });
            return `<path d="${d}" fill="none" stroke="${ink}" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round"${dashAttr(dash)}/>`;
        }
        function frame(w, mini = false) {
            const left = mini ? 1 : w < 370 ? 49 : 56;
            const right = mini ? 1 : 4;
            const step = (w - left - right) / buckets.length;
            const x = (j) => left + (j + 0.5) * step;
            return { left, right, step, x };
        }
        // Draw the static geometry once. The returned function only moves the shared
        // selection marker when the pointer or keyboard changes the active time.
        function buildChart(el, k, line, mini) {
            const w = Math.round(el.clientWidth),
                h = Math.round(el.clientHeight);
            if (w < 10 || h < 10) return null;
            const { left, right, step, x } = frame(w, mini);
            const focus = !!state.solo && !mini;
            const top = mini ? 4 : focus ? 34 : 13;
            const bottom = h - (mini ? 4 : focus ? 31 : 11);
            const isTotal = k === "qty";
            const bar = mini ? Math.max(1, step * 0.66) : Math.min(46, step * 0.57);
            const vals = points[line].map((point) => point[k]);
            const refs = mini ? [] : points.all.map((point) => (line === "all" ? averages.all[k] : point[k]));
            const [floor, ceiling] = mini ? scales[k] : domain(k, vals.concat(refs));
            const y = (v) => bottom - ((bottom - top) * (v - floor)) / (ceiling - floor);
            const ink = color(k);
            let behind = "",
                main = "",
                guide = "",
                annotations = "";
            if (!mini) {
                const ticks = focus ? [0, 0.25, 0.5, 0.75, 1] : [0, 0.5, 1];
                for (const f of ticks) {
                    const n = floor + (ceiling - floor) * f;
                    behind += rule(left, y(n), w - right, y(n), f === 0 ? "var(--line)" : "var(--hair)");
                    const tick = isTotal
                        ? n >= 100000
                            ? number(n / 10000) + "萬"
                            : number(n)
                        : Number(n.toFixed(2)) + "%";
                    behind += label(left - 6, y(n) + 4, tick, "end");
                }
                const stride =
                    grain === "shift" ? (state.filter === "both" ? 2 : 1) : Math.max(1, Math.ceil(47 / step));
                for (let j = stride; j < buckets.length; j += stride)
                    behind += rule(x(j) - step / 2, top, x(j) - step / 2, bottom, "var(--hair)", 0.85, "2 4");
            }
            if (isTotal) {
                vals.forEach((v, j) => {
                    if (v != null && v > 0)
                        main += rect(
                            x(j) - bar / 2,
                            y(v),
                            bar,
                            bottom - y(v),
                            "var(--mutebar)",
                            mini ? 1 : Math.min(bar / 5, 3.5)
                        );
                    if (v === 0 && !mini && !focus) annotations += label(x(j), bottom - 5, "0");
                });
            }
            if (!mini) {
                const guideLine = (stroke, size) =>
                    (line === "all" || buckets.length === 1) && refs[0] != null
                        ? rule(left, y(refs[0]), w - right, y(refs[0]), stroke, size, "5 5")
                        : curve(refs, x, y, stroke, size, "5 5");
                if (isTotal) guide += '<g opacity=".8">' + guideLine("var(--paper)", 3.5) + "</g>";
                guide += guideLine("var(--ref)", 1.65);
            }
            if (!isTotal) {
                main += curve(vals, x, y, ink, mini ? 1.9 : 2.6);
                if (mini)
                    vals.forEach((v, j) => {
                        if (v != null && vals[j - 1] == null && vals[j + 1] == null)
                            main += dot(x(j), y(v), 2.5, ink);
                    });
                if (!mini)
                    vals.forEach((v, j) => {
                        if (v != null && (step >= 12 || (vals[j - 1] == null && vals[j + 1] == null)))
                            main += dot(x(j), y(v), step < 19 ? 2.3 : 2.85, "var(--paper)", ink, 1.65);
                        if (v == null) {
                            const hint = step >= 37 ? (points[line][j].count ? "無投入" : "缺資料") : "—";
                            annotations += rect(
                                x(j) - Math.min(18, 0.46 * step),
                                bottom - 18,
                                Math.min(36, 0.92 * step),
                                18,
                                "var(--paper)",
                                4
                            );
                            annotations += label(x(j), bottom - 5, hint, "middle", "trend-gap");
                        }
                    });
            }
            if (focus && vals.some((v) => v != null)) {
                const valid = vals.filter((v) => v != null);
                const high = Math.max(...valid),
                    low = Math.min(...valid);
                const detail = (v, upper) => {
                    const j = vals.indexOf(v),
                        cx = x(j),
                        cy = y(v);
                    const tx = Math.max(left + 38, Math.min(w - 49, cx));
                    const ty = upper ? 16 : h - 6;
                    const text = (upper ? "最高 " : "最低 ") + fmt(v, k);
                    const base = upper ? cy - 7 : isTotal ? bottom + 2 : cy + 7;
                    const end = upper ? ty + 4 : ty - 12;
                    return (
                        rule(cx, base, cx, end, ink, 1, "2 3") + label(tx, ty, text, "middle", "trend-note")
                    );
                };
                annotations += detail(high, true);
                if (low !== high) annotations += detail(low, false);
            }
            // Insert configurable line labels via setAttribute, outside the SVG markup.
            const desc =
                lineName(line) +
                " " +
                metric(k, line === "all") +
                "，" +
                vals.map((v, j) => stamp(j) + " " + fmt(v, k)).join("，");
            el.innerHTML = svg(
                w,
                h,
                behind +
                    '<g class="trend-bg"></g>' +
                    (isTotal ? main + '<g class="trend-bar"></g>' + guide : guide + main) +
                    '<g class="trend-point"></g>' +
                    annotations,
                ""
            );
            el.firstElementChild.setAttribute("aria-label", desc);
            const bg = el.querySelector(".trend-bg"),
                barGroup = el.querySelector(".trend-bar"),
                spot = el.querySelector(".trend-point");
            const move = (j) => {
                if (j < 0) {
                    bg.innerHTML = "";
                    spot.innerHTML = "";
                    if (barGroup) barGroup.innerHTML = "";
                    return;
                }
                const cx = x(j),
                    v = vals[j],
                    r = mini ? 3.5 : 5.1;
                const band = mini ? Math.max(3, step * 0.86) : Math.min(56, step * 0.88);
                bg.innerHTML =
                    (mini ? "" : rect(cx - band / 2, top - 8, band, bottom - top + 14, "var(--sel)", 5)) +
                    (v == null
                        ? ""
                        : rule(
                              cx,
                              mini ? 0 : top - 6,
                              cx,
                              mini ? h : bottom + 4,
                              mini ? "var(--ref)" : "var(--guide)",
                              mini ? 1 : 1.15
                          ));
                if (barGroup)
                    barGroup.innerHTML =
                        v > 0
                            ? rect(
                                  cx - bar / 2,
                                  y(v),
                                  bar,
                                  bottom - y(v),
                                  ink,
                                  mini ? 1 : Math.min(bar / 5, 3.5)
                              )
                            : "";
                spot.innerHTML =
                    v == null
                        ? ""
                        : isTotal
                          ? v === 0
                              ? dot(cx, bottom, 2.8, ink)
                              : ""
                          : dot(cx, y(v), r + 1.2, "var(--paper)") +
                            dot(cx, y(v), r, ink, "var(--paper)", mini ? 0.9 : 1.4);
            };
            const fromEvent = (e) => {
                const bounds = el.getBoundingClientRect();
                const j = Math.max(
                    0,
                    Math.min(
                        buckets.length - 1,
                        Math.floor((((e.clientX - bounds.left) * w) / bounds.width - left) / step)
                    )
                );
                return j;
            };
            if (!mini) {
                el.onpointermove = (e) => {
                    if (e.pointerType !== "mouse") return;
                    const idx = fromEvent(e);
                    if (hover !== idx) {
                        hover = idx;
                        read(idx);
                    }
                };
                el.onpointerleave = () => {
                    if (hover != null) {
                        hover = null;
                        read(state.index);
                    }
                };
                el.onclick = (e) => pick(fromEvent(e));
            } else {
                el.onclick = (e) =>
                    navigate({
                        mode: line === "all" ? "all" : "line",
                        line: line === "all" ? state.line : line,
                        anchor: anchorFor(fromEvent(e)),
                        solo: null,
                        period: false,
                    });
            }
            return move;
        }
        function drawAxis(chosen) {
            const w = Math.round(axis.clientWidth);
            const both = grain === "shift" && state.filter === "both";
            axis.style.height = both ? "44px" : "27px";
            const { step, x, left } = frame(w);
            let content = "";
            if (both)
                buckets.forEach((bucket, j) => {
                    if (j === chosen) {
                        const width = Math.min(step * 0.94, 26);
                        content += rect(x(j) - width / 2, 0, width, 20, "var(--sel)", 5);
                    }
                    content += label(
                        x(j),
                        14,
                        shiftLabel(bucket.slots[0])[0],
                        "middle",
                        j === chosen ? "trend-mark" : ""
                    );
                });
            const group = both ? 2 : 1,
                count = Math.ceil(buckets.length / group);
            const target = Math.floor(chosen / group);
            const compact = group * step < 34 && grain === "shift";
            const tx = (j) =>
                Math.min(
                    w - 17,
                    Math.max(
                        left + 10,
                        x(j * group) + (both && j * group + 1 < buckets.length ? step / 2 : 0)
                    )
                );
            const spacing = Math.max(1, Math.ceil((compact ? 24 : 36) / (group * step)));
            const slots = [target];
            const add = (j) => {
                if (j >= 0 && j < count && !slots.some((i) => Math.abs(tx(i) - tx(j)) < (compact ? 22 : 34)))
                    slots.push(j);
            };
            add(0);
            add(count - 1);
            for (let j = 0; j < count; j += spacing) add(j);
            slots.sort((a, b) => a - b);
            for (const j of slots) {
                const bucket = buckets[j * group];
                const text = compact
                    ? String(Number(iso(bucket.start).slice(-2)))
                    : D.shortDate(bucket.start);
                content += label(tx(j), both ? 36 : 18, text, "middle", j === target ? "trend-mark" : "");
            }
            axis.innerHTML = svg(
                w,
                both ? 44 : 27,
                content,
                D.dateLabel(state.start, state.end) +
                    "，" +
                    grainLabel(grain) +
                    "，" +
                    (both ? "每日依序白班、晚班" : grain === "week" ? "週期起日" : "起班日")
            );
            find(".trend-axis-label").textContent =
                grain === "week"
                    ? "每週起始日"
                    : grain === "day"
                      ? "生產日期"
                      : both
                        ? "起班日 · 班別"
                        : "起班日 · " + shiftLabel(state.anchor);
            axis.onclick = (e) => {
                const a = axis.getBoundingClientRect();
                let j = Math.max(
                    0,
                    Math.min(buckets.length - 1, Math.floor((e.clientX - a.left - left) / step))
                );
                if (e.clientY - a.top > (both ? 20 : 0)) {
                    const dayIndex = slots.find(
                        (i) => Math.abs(tx(i) - (e.clientX - a.left)) <= Math.min(16, group * step * 0.48 + 6)
                    );
                    if (dayIndex != null) j = dayIndex * group + (both ? state.anchor % 2 : 0);
                }
                pick(Math.min(j, buckets.length - 1));
            };
        }

        function diff(k, v, old, hasData) {
            if (v == null) return { s: hasData ? "無投入" : "缺資料", changed: false };
            if (old == null) return { s: "無對照資料", changed: false };
            const d = v - old;
            const positive = d > 0;
            if (Math.abs(d) < 0.000001) return { s: "持平", changed: false };
            const small = Math.abs(d) < (k === "qty" ? 0.05 : 0.005);
            const value = small ? (k === "qty" ? "< 0.1" : "< 0.01") : val(Math.abs(d), k);
            return {
                s: (positive ? "↑ " : "↓ ") + value + (k === "qty" ? " 片" : " 個百分點"),
                changed: true,
            };
        }
        function pick(index) {
            if (!buckets[index]) return;
            hover = null;
            state.anchor = anchorFor(index);
            state.index = index;
            state.period = false;
            read(index, true);
        }
        function navigate(patch, focus) {
            Object.assign(state, patch);
            render();
            if (focus) find(focus)?.focus({ preventScroll: true });
        }
        function createStrips() {
            const isAll = state.mode === "all";
            const shown = state.solo ? [state.solo] : keys;
            overview.dataset.solo = String(!!state.solo);
            strips.innerHTML = shown
                .map((k) => {
                    const name = metric(k, isAll);
                    const action = state.solo ? "還原三項指標" : "放大" + name;
                    return `<section class="trend-strip" style="--ink:${color(k)}" aria-label="${name}">
                <div class="trend-read">
                    <div class="trend-metric">${name}
                        <button type="button" data-focus="${k}" aria-label="${action}" title="${action}">
                            ${state.solo ? closeIcon : openIcon}
                        </button>
                    </div>
                    <div class="trend-value"></div>
                    <div class="trend-change"></div>
                    <div class="trend-ref"></div>
                </div>
                <div class="trend-chart"></div>
            </section>`;
                })
                .join("");
            graphs = all(".trend-strip").map((el, j) => {
                const k = shown[j];
                return {
                    k,
                    value: el.querySelector(".trend-value"),
                    delta: el.querySelector(".trend-change"),
                    ref: el.querySelector(".trend-ref"),
                    move: buildChart(el.querySelector(".trend-chart"), k, rowKey(), false),
                };
            });
            context.hidden = !state.solo;
        }
        function createMatrix() {
            const lines = ["all", ...names];
            // Column scales stay fixed while the selected time or sort order changes.
            scales = Object.fromEntries(
                keys.map((k) => [
                    k,
                    domain(
                        k,
                        lines.flatMap((l) => points[l].map((p) => p[k]))
                    ),
                ])
            );
            const header = keys
                .map((k) => {
                    const title =
                        k === "qty"
                            ? grain === "shift" && !periodMode()
                                ? "投入量 (片)"
                                : "每班投入 (片)"
                            : metric(k);
                    const text = k === "qty" ? "投入 (片)" : k.toUpperCase() + " %";
                    const active = state.sort === k;
                    const direction = active ? (state.asc ? "ascending" : "descending") : "none";
                    const symbol = active ? (state.asc ? "↑" : "↓") : "↕";
                    const nextOrder =
                        active && !state.asc ? "由低到高" : active ? "還原線體順序" : "由高到低";
                    return `<th scope="col" aria-sort="${direction}">
                <button type="button" class="trend-column" style="--ink:${color(k)}" data-sort="${k}"
                        aria-label="依${title}排序" title="依${title}${nextOrder}">
                    <span class="trend-long">${title}</span>
                    <span class="trend-short">${text}</span>
                    <small aria-hidden="true">${symbol}</small>
                </button>
            </th>`;
                })
                .join("");
            // Keys are local identifiers. User-configured labels are inserted as text below.
            const rows = lines
                .map((key) => {
                    const cells = keys
                        .map(
                            (k) => `<td><div class="trend-spark">
                    <div class="trend-mini" data-key="${k}" data-row="${key}"></div><b></b>
                </div></td>`
                        )
                        .join("");
                    return `<tr class="${key === "all" ? "trend-average" : ""}">
                    <th scope="row"><button type="button" data-line="${key}"><span></span>${arrow}</button></th>
                    ${cells}
                </tr>`;
                })
                .join("");
            matrix.innerHTML = `<table aria-label="各線體趨勢與數值">
            <caption></caption>
            <thead><tr><th scope="col">線體</th>${header}</tr></thead>
            <tbody>${rows}</tbody>
        </table>`;
            for (const button of all("[data-line]")) {
                const l = button.dataset.line;
                button.querySelector("span").textContent = lineName(l);
                button.setAttribute("aria-label", "查看" + lineName(l) + "趨勢");
                const coverage = averages[l].count + " / " + averages[l].expected + " 班";
                button.title = lineName(l) + " · " + coverage;
                button.classList.toggle("trend-incomplete", averages[l].count < averages[l].expected);
            }
            minis = all(".trend-mini").map((el) => {
                const k = el.dataset.key,
                    l = el.dataset.row;
                return { k, l, value: el.nextElementSibling, move: buildChart(el, k, l, true) };
            });
        }
        function orderRows(idx) {
            const k = state.sort;
            if (!k) return;
            const tbody = matrix.querySelector("tbody");
            const get = (n) => (periodMode() ? averages[n] : points[n][idx])[k];
            const sorted = names.slice().sort((a, b) => {
                const av = get(a),
                    bv = get(b);
                if (av == null || bv == null) return Number(av == null) - Number(bv == null);
                return (av - bv) * (state.asc ? 1 : -1);
            });
            for (const n of sorted)
                tbody.appendChild(tbody.querySelector('[data-line="' + n + '"]').closest("tr"));
        }
        function read(idx, announce = false) {
            const isMatrix = state.mode === "matrix";
            const aggregate = periodMode();
            const isAll = state.mode === "all";
            const row = rowKey();
            const selected = points[row][idx];
            const bucket = buckets[idx];
            const prior = isMatrix ? null : D.comparison(groups.get(row), bucket);
            const summary = aggregate ? averages[row] : selected;
            const name = aggregate ? "區間平均" : stamp(idx);
            now.textContent = name;
            prevButton.hidden = nextButton.hidden = aggregate;
            prevButton.disabled = idx === 0;
            nextButton.disabled = idx === buckets.length - 1;
            previous.textContent = prior?.count ? "較 " + bucket.previous : "無對照資料";
            setPressed(period, aggregate);
            period.textContent = aggregate
                ? "回到" + { week: "單週", day: "單日", shift: "單班" }[grain]
                : "區間平均";
            zoom.hidden = !state.parent && (grain === "shift" || aggregate);
            if (isMatrix) {
                for (const m of minis) {
                    m.move?.(aggregate ? -1 : idx);
                    const result = aggregate ? averages[m.l] : points[m.l][idx];
                    m.value.textContent = m.k === "qty" ? val(result.qty, m.k) : fmt(result[m.k], m.k);
                }
                orderRows(idx);
                matrix.querySelector("caption").textContent =
                    (aggregate ? "區間平均" : "選取 " + stamp(idx)) +
                    "　·　同欄刻度一致　·　" +
                    (aggregate || grain !== "shift" ? "每線每班平均投入" : "全線投入以每線平均顯示");
            } else {
                for (const g of graphs) {
                    const k = g.k,
                        v = selected[k];
                    g.value.innerHTML = val(v, k) + (v == null ? "" : "<small>" + unit(k) + "</small>");
                    const delta = diff(k, v, prior?.[k], selected.count);
                    g.delta.textContent = delta.s;
                    g.delta.dataset.changed = String(delta.changed);
                    g.delta.setAttribute("aria-label", previous.textContent + " " + delta.s);

                    g.ref.innerHTML =
                        (isAll ? "區間平均" : "全線平均") +
                        " <b>" +
                        fmt(isAll ? averages.all[k] : points.all[idx][k], k) +
                        "</b>";
                    g.move?.(idx);
                }
                drawAxis(idx);
                if (state.solo) {
                    const k = state.solo;
                    const title =
                        k === "qty" ? (isAll ? "區間每線每班平均" : "區間每班平均") : "區間加權排片率";
                    const rawTitle = k === "qty" ? "區間投入合計" : "所選 NG / 投入";
                    const count = k === "aoi" ? selected.aoiCount : selected.aiCount;
                    const raw =
                        k === "qty"
                            ? number(averages[row].total) + " 片"
                            : selected.count
                              ? `${number(count)} / ${number(selected.total)} 片`
                              : "—";
                    const previousName =
                        grain === "week" ? "前週同期" : grain === "day" ? "前一日" : "前日同班";
                    context.innerHTML = `<span>${previousName}<strong>${fmt(prior?.[k], k)}</strong></span>
                    <span>${title}<strong>${fmt(averages[row][k], k)}</strong></span>
                    <span>${rawTitle}<strong>${raw}</strong></span>`;
                }
            }
            find(".trend-scope strong").textContent = aggregate
                ? "區間合計"
                : row === "all"
                  ? "全線合計"
                  : lineName(row) + " 合計";
            find(".trend-n").textContent =
                (aggregate ? "" : stamp(idx) + " · ") +
                (row === "all" ? summary.lines + " / " + names.length + " 線 · " : "") +
                "已回報 " +
                summary.count +
                " / " +
                summary.expected +
                " 班";
            find(".trend-sums").innerHTML = [
                ["投入", summary.total],
                ["AOI NG", summary.aoiCount],
                ["AI NG", summary.aiCount],
            ]
                .map(
                    ([key, n]) =>
                        "<span>" +
                        key +
                        "<strong>" +
                        (summary.count ? number(n) + " 片" : "—") +
                        "</strong></span>"
                )
                .join("");
            if (announce) {
                find(".trend-assist").textContent =
                    (isMatrix ? "多線比較" : lineName(row)) +
                    "，" +
                    name +
                    "，" +
                    keys.map((k) => metric(k, row === "all") + " " + fmt(summary[k], k)).join("，");
            }
        }

        function render() {
            hover = null;
            if (state.mode === "matrix") state.solo = null;
            if (state.mode !== "matrix") state.period = false;
            regroup();
            updateRange();
            updateStatus();
            all("[data-view]").forEach((b) => setPressed(b, state.mode === b.dataset.view));
            all("[data-shift-filter]").forEach((b) => setPressed(b, state.filter === b.dataset.shiftFilter));
            find('[data-view="line"]').disabled = !entries.length;
            select.value = state.line;
            chooseLine.hidden = state.mode !== "line";
            previous.hidden = state.mode === "matrix";
            period.hidden = state.mode !== "matrix";
            const hasData = !!averages[rowKey()].count;
            find(".trend-nav").hidden = find(".trend-foot").hidden = !hasData;
            if (!state.parent && !hasData) zoom.hidden = true;
            overview.hidden = state.mode === "matrix" || !hasData;
            matrix.hidden = state.mode !== "matrix" || !hasData;
            graphs = [];
            minis = [];
            strips.replaceChildren();
            matrix.replaceChildren();
            if (!hasData) {
                find(".trend-assist").textContent = "";
                return;
            }
            if (!matrix.hidden) createMatrix();
            else createStrips();
            read(state.index, true);
        }

        find(".trend-reload").addEventListener("click", () =>
            open(
                entries.map((e) => e.line),
                zoneName
            )
        );
        select.addEventListener("change", () => navigate({ line: select.value }));
        custom.addEventListener("click", () => showCalendar(form.hidden));
        function cancelDates() {
            showCalendar(false);
            custom.focus({ preventScroll: true });
        }
        find(".trend-cancel").addEventListener("click", cancelDates);
        form.addEventListener("keydown", (e) => {
            if (e.key === "Escape") {
                e.preventDefault();
                cancelDates();
            }
            if (e.key === "Enter" && e.target.tagName === "INPUT") {
                e.preventDefault();
                applyDates();
            }
        });
        form.addEventListener("input", () => {
            invalid.hidden = true;
            rangeMessage();
        });
        function applyDates() {
            updateClock();
            const message = rangeMessage();
            if (message) {
                invalid.textContent = message;
                invalid.hidden = false;
                return;
            }
            setRange(dayNumber(from.value), dayNumber(to.value));
            custom.focus({ preventScroll: true });
        }
        find(".trend-confirm").addEventListener("click", applyDates);
        zoom.addEventListener("click", () => {
            if (state.parent) {
                Object.assign(state, state.parent, { parent: null, period: false });
                query();
            } else {
                const b = buckets[state.index];
                setRange(b.start, b.end, 0, {
                    start: state.start,
                    end: state.end,
                    preset: state.preset,
                    anchor: state.anchor,
                });
            }
        });
        root.addEventListener("click", (e) => {
            const button = e.target.closest("button");
            if (!button || button.disabled) return;
            const a = button.dataset;
            if (a.days) {
                updateClock();
                const days = Number(a.days);
                setRange(yesterday - days + 1, yesterday, days);
            } else if (a.view && state.mode !== a.view) navigate({ mode: a.view, period: false, solo: null });
            else if (a.shiftFilter && a.shiftFilter !== state.filter) navigate({ filter: a.shiftFilter });
            else if (a.delta) {
                pick(state.index + Number(a.delta));
            } else if (a.focus)
                navigate({ solo: state.solo ? null : a.focus }, '[data-focus="' + a.focus + '"]');
            else if (a.sort) {
                const same = state.sort === a.sort;
                navigate(
                    { sort: same && state.asc ? null : a.sort, asc: same && !state.asc },
                    '[data-sort="' + a.sort + '"]'
                );
            } else if (a.line)
                navigate(
                    {
                        mode: a.line === "all" ? "all" : "line",
                        line: a.line === "all" ? state.line : a.line,
                        period: false,
                        solo: null,
                    },
                    "[data-view][aria-pressed=true]"
                );
            else if (button === period) navigate({ period: !state.period });
        });
        find(".trend-step").addEventListener("keydown", (e) => {
            if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
            e.preventDefault();
            pick(
                e.key === "Home"
                    ? 0
                    : e.key === "End"
                      ? buckets.length - 1
                      : state.index + (e.key === "ArrowLeft" ? -1 : 1)
            );
        });

        let width = panel.clientWidth;
        const resize = new ResizeObserver(() => {
            if (panel.clientWidth === width || !panel.clientWidth) return;
            width = panel.clientWidth;
            if (controller && !controller.signal.aborted) render();
        });
        resize.observe(panel);
        return { open, close };
    }
    window.CAPIHistoryTrend = { create };
})();
