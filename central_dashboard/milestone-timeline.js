(function () {
    "use strict";

    const DAY = 86400000;
    const FONT = 'Inter, "Segoe UI", "Microsoft JhengHei", sans-serif';
    const LIGHT = { paper: "#ffffff", ink: "#17364a", muted: "#536c7c", grid: "#dce6eb",
        stripe: "#f6f9fb", test: "#21669b", live: "#08785b", link: "#79a8a7" };
    const DARK = { paper: "#101c29", ink: "#ebf5fa", muted: "#a5bac8", grid: "#304252",
        stripe: "#152331", test: "#74c8ff", live: "#65dbb0", link: "#548e91" };
    let report = null;
    let chart = null;

    // Both events share a calendar-day axis. Keep the PC's recorded date in every viewer's time zone.
    function calendarDay(value) {
        const date = typeof value === "string" ? value.slice(0, 10) : "";
        if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) return null;
        const ms = Date.parse(date + "T00:00:00Z");
        return Number.isFinite(ms) && new Date(ms).toISOString().startsWith(date) ? ms / DAY : null;
    }

    function dateLabel(day) {
        return new Date(day * DAY).toISOString().slice(0, 10).replaceAll("-", "/");
    }

    function buildReport(entries, title, pending) {
        const rows = [];
        const dates = [];
        const names = new Map();
        let tests = 0;
        let launches = 0;
        for (const { line, device, process, testTime, productionDate } of entries) {
            const name = line.line || line.id;
            names.set(name, (names.get(name) || 0) + 1);
            const test = calendarDay(testTime);
            const live = calendarDay(productionDate);
            if (test !== null) { dates.push(test); tests++; }
            if (live !== null) { dates.push(live); launches++; }
            if (test === null && live === null) continue;
            const context = [line.factory, process, line.enabled === false ? "已停用" : ""].filter(Boolean).join(" · ");
            rows.push({ name, context, device, test, live, testTime, productionDate });
        }
        for (const row of rows) {
            if (names.get(row.name) > 1) row.context = row.device + " · " + row.context;
        }
        const first = dates.length ? Math.min(...dates) : null;
        const last = dates.length ? Math.max(...dates) : null;
        let period = "";
        if (first !== null) {
            period = dateLabel(first);
            if (last !== first) period += " — " + dateLabel(last);
        }
        const coverage = rows.length + " / " + entries.length + " 條線有日期";
        return { title, rows, first, last, tests, launches, total: entries.length, pending,
            subtitle: [period, coverage].filter(Boolean).join("　·　") };
    }

    function calendarAxis(first, last) {
        const span = last - first;
        const padding = Math.max(1, Math.ceil(span * 0.045));
        const min = first - padding;
        const max = last + padding;
        const ticks = [];
        const monthly = span >= 70;
        if (monthly) {
            const start = new Date(min * DAY);
            const month = 12 * start.getUTCFullYear() + start.getUTCMonth();
            const stride = [1, 2, 3, 6, 12].find((n) => span / (30.44 * n) <= 8) || 12 * Math.ceil(span / (365.25 * 8));
            for (let i = Math.ceil(month / stride) * stride; ; i += stride) {
                const day = new Date(0).setUTCFullYear(Math.floor(i / 12), i % 12, 1) / DAY;
                if (day > max) break;
                if (day >= min) ticks.push(day);
            }
        } else {
            const stride = [1, 2, 7, 14].find((n) => (max - min) / n <= 8);
            const anchor = stride >= 7 ? 4 : 0; // Monday for weekly ticks.
            for (let i = anchor + Math.ceil((min - anchor) / stride) * stride; i <= max; i += stride) ticks.push(i);
        }
        return { min, max, ticks, monthly };
    }

    function chartConfig(model, colors, exporting) {
        const { rows } = model;
        const axis = calendarAxis(model.first, model.last);
        const acrossYears = dateLabel(model.first).slice(0, 4) !== dateLabel(model.last).slice(0, 4);
        const markLabel = (day) => acrossYears ? dateLabel(day) : dateLabel(day).slice(5);
        const shortLabel = (text) => text.length > 24 ? text.slice(0, 23) + "…" : text;
        const points = (field) => rows.flatMap((row, y) => row[field] === null ? [] : [{ x: row[field], y }]);
        const decorations = {
            id: "milestoneDates",
            beforeDraw({ ctx, width, height, chartArea }) {
                ctx.fillStyle = colors.paper;
                ctx.fillRect(0, 0, width, height);
                const lane = chartArea.height / rows.length;
                ctx.fillStyle = colors.stripe;
                for (let i = 0; i < rows.length; i += 2) {
                    ctx.fillRect(chartArea.left, chartArea.top + i * lane, chartArea.width, lane);
                }
            },
            beforeDatasetsDraw({ ctx, scales: { x, y } }) {
                ctx.save();
                ctx.strokeStyle = colors.link;
                ctx.lineWidth = 3;
                ctx.lineCap = "round";
                for (const [i, row] of rows.entries()) {
                    if (row.test === null || row.live === null || row.test >= row.live) continue;
                    const cy = y.getPixelForValue(i);
                    ctx.beginPath();
                    ctx.moveTo(x.getPixelForValue(row.test), cy);
                    ctx.lineTo(x.getPixelForValue(row.live), cy);
                    ctx.stroke();
                }
                ctx.restore();
            },
            afterDatasetsDraw({ ctx, scales: { x, y }, chartArea: area }) {
                ctx.save();
                ctx.font = "600 13px " + FONT;
                ctx.textBaseline = "middle";
                ctx.textAlign = "left";
                function label(day, cy, color, offsetY) {
                    const text = markLabel(day);
                    const px = x.getPixelForValue(day);
                    const width = ctx.measureText(text).width;
                    let left = px + 11;
                    if (left + width > area.right) left = px - width - 11;
                    if (left < area.left) left = px + 11;
                    if (offsetY) left = Math.max(area.left + 2, Math.min(area.right - width - 2, px - width / 2));
                    ctx.fillStyle = color;
                    ctx.fillText(text, left, cy + offsetY);
                }
                for (const [i, row] of rows.entries()) {
                    const cy = y.getPixelForValue(i);
                    const pair = row.test !== null && row.live !== null;
                    const separate = pair && row.test !== row.live;
                    if (row.test !== null && row.test !== row.live) {
                        label(row.test, cy, colors.test, separate ? -12 : 0);
                    }
                    if (row.live !== null) label(row.live, cy, colors.live, separate ? 12 : 0);
                }
                ctx.restore();
            },
            afterDraw({ ctx, width, height }) {
                if (!exporting) return;
                ctx.save();
                ctx.font = "13px " + FONT;
                ctx.fillStyle = colors.muted;
                ctx.textAlign = "left";
                ctx.textBaseline = "alphabetic";
                ctx.fillText(sourceNote(model), 12, height - 10, width - 24);
                ctx.restore();
            }
        };
        return {
            type: "scatter",
            data: { datasets: [
                { label: "首次測試（" + model.tests + " 條）", data: points("test"), pointStyle: "circle", pointRadius: 7,
                    borderColor: colors.test, backgroundColor: colors.paper, pointBorderWidth: 2.5, order: 2 },
                { label: "正式上線（" + model.launches + " 條）", data: points("live"), pointStyle: "rectRot", pointRadius: 5.5,
                    borderColor: colors.live, backgroundColor: colors.live, pointBorderWidth: 1, order: 1 }
            ] },
            plugins: [decorations],
            options: {
                responsive: !exporting, maintainAspectRatio: false, animation: false, parsing: false,
                devicePixelRatio: exporting ? Math.min(2, 16000 / (rows.length * 46 + 180)) : undefined,
                font: { family: FONT }, color: colors.muted, layout: { padding: { left: 12, right: 16, bottom: exporting ? 30 : 8 } },
                elements: { point: { hitRadius: 7, hoverRadius: 8 } },
                plugins: {
                    title: { display: exporting, text: model.title + "｜線體測試與上線時程", color: colors.ink,
                        align: "start", font: { family: FONT, size: 22, weight: "bold" }, padding: { top: 16, bottom: 5 } },
                    subtitle: { display: exporting, text: model.subtitle + (model.pending ? "　·　仍有線體查詢中" : ""),
                        align: "start", color: colors.muted, font: { family: FONT, size: 14 } },
                    legend: { display: exporting, reverse: true, align: "end", labels: { usePointStyle: true, color: colors.ink,
                        font: { family: FONT, size: 14 }, padding: 16 } },
                    tooltip: { callbacks: {
                        title: ([item]) => rows[item.parsed.y].name + " · " + rows[item.parsed.y].device,
                        label: (item) => {
                            const row = rows[item.parsed.y];
                            return ["首次測試　" + (row.testTime || "無可用日期"), "正式上線　" + (row.productionDate || "無可用日期")];
                        }
                    }, filter: (item, index) => index === 0 }
                },
                scales: {
                    x: { type: "linear", position: "top", min: axis.min, max: axis.max,
                        afterBuildTicks: (scale) => { scale.ticks = axis.ticks.map((value) => ({ value })); },
                        ticks: { autoSkip: true, maxTicksLimit: 8, maxRotation: 0, color: colors.muted, padding: 8,
                            callback: (v) => axis.monthly ? dateLabel(v).slice(0, 7) : markLabel(v) },
                        border: { display: false }, grid: { drawTicks: false, color: colors.grid } },
                    y: { type: "linear", reverse: true, min: -0.5, max: rows.length - 0.5,
                        afterBuildTicks: (scale) => { scale.ticks = rows.map((_, value) => ({ value })); },
                        ticks: { autoSkip: false, crossAlign: "far", padding: 10, color: colors.ink,
                            font: { family: FONT, size: 13, weight: "600" },
                            callback: (v) => [shortLabel(rows[v].name), shortLabel(rows[v].context)] },
                        border: { display: false }, grid: { display: false } }
                }
            }
        };
    }

    function redraw() {
        if (!report || !report.rows.length || typeof Chart === "undefined") return;
        if (chart) chart.destroy();
        const colors = document.documentElement.dataset.theme === "dark" ? DARK : LIGHT;
        chart = new Chart(document.getElementById("milestone-chart"), chartConfig(report, colors, false));
    }

    function clear() {
        if (chart) chart.destroy();
        chart = null;
        report = null;
    }

    function sourceNote(model) {
        const missing = model.total - model.tests;
        const note = ["首次測試採設備最早留存的推論請求，正式上線採設備設定日期。"];
        if (missing && !model.pending) note.push(missing + " 條線未取得首次測試日期。");
        return note.join("");
    }

    function render(entries, title, pending, datesChanged) {
        report = buildReport(entries, title, pending);
        const hasChart = report.rows.length > 0 && typeof Chart !== "undefined";
        document.getElementById("milestone-period").textContent = report.subtitle;
        document.getElementById("milestone-test-count").textContent = report.tests;
        document.getElementById("milestone-live-count").textContent = report.launches;
        document.getElementById("milestone-download").disabled = !hasChart;
        document.getElementById("milestone-scroll").hidden = !hasChart;
        const empty = document.getElementById("milestone-empty");
        empty.hidden = hasChart;
        if (hasChart) {
            document.getElementById("milestone-stage").style.height = rowsHeight(report) + "px";
            if (!chart || datesChanged) redraw();
        } else {
            if (chart) chart.destroy();
            chart = null;
            if (!entries.length) empty.textContent = "此廠區尚未設定線體。";
            else if (typeof Chart === "undefined") {
                empty.textContent = "圖表元件無法載入，可查看下方時間明細。";
                document.getElementById("milestone-details").open = true;
            } else empty.textContent = pending ? "正在查詢首次測試時間…" : "目前沒有可繪製的日期，可展開時間明細查看各線狀態。";
        }
        const missing = entries.length - report.rows.length;
        const caption = [];
        if (pending) caption.push(pending + " 條線正在查詢首次測試時間");
        else if (missing && hasChart) caption.push(missing + " 條線尚無日期，可展開時間明細查看");
        if (hasChart) caption.push(sourceNote(report));
        document.getElementById("milestone-caption").textContent = caption.join("。");
    }

    function rowsHeight(model) {
        return 48 + model.rows.length * 46;
    }

    async function download() {
        const model = report;
        if (!model || !model.rows.length) return;
        const canvas = document.createElement("canvas");
        canvas.width = 1400;
        canvas.height = rowsHeight(model) + 130;
        let copy;
        try {
            copy = new Chart(canvas, chartConfig(model, LIGHT, true));
            const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
            if (!blob) throw new Error("empty image");
            const link = document.createElement("a");
            link.href = URL.createObjectURL(blob);
            link.download = "線體測試與上線時程_" + dateLabel(model.last).replaceAll("/", "-") + ".png";
            link.click();
            window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
        } catch (_error) {
            document.getElementById("milestone-caption").textContent = "PNG 產生失敗，請重試。";
        } finally {
            if (copy) copy.destroy();
        }
    }

    if (typeof module !== "undefined" && module.exports) module.exports = { buildReport, calendarAxis };
    if (typeof window !== "undefined") {
        window.CAPIMilestoneTimeline = { render, redraw, clear };
        document.addEventListener("DOMContentLoaded", () => {
            document.getElementById("milestone-download").addEventListener("click", download);
        });
    }
})();
