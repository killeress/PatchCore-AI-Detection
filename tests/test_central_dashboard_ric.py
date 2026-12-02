import json
from datetime import datetime
from unittest.mock import Mock

import pytest

import capi_web
from capi_web import CAPIWebHandler


@pytest.fixture
def ric_request(monkeypatch):
    handler = object.__new__(CAPIWebHandler)
    handler.path = "/api/central-dashboard/ric"
    handler._detect_central_dashboard_webserver_ip = Mock(return_value="10.174.37.81")
    handler._send_json = Mock()
    clock = Mock()
    connection = Mock()
    connection.return_value.getresponse.return_value.status = 200
    monkeypatch.setattr(capi_web, "datetime", clock)
    monkeypatch.setattr(capi_web.http.client, "HTTPConnection", connection)
    return handler, clock, connection


def ric_row(machine, count, *, date="2026-12-02", shift="白班"):
    return {
        "MACH_ID": machine,
        "RIC_OK_COUNT": count,
        "DAY_TIME": date,
        "DAY_CLASS": shift,
    }


def set_ric_response(clock, connection, now, rows, *, finished=None):
    clock.now.side_effect = [datetime.fromisoformat(now), datetime.fromisoformat(finished or now)]
    connection.return_value.getresponse.return_value.read.return_value = json.dumps(rows).encode()


@pytest.mark.parametrize(
    "now, shift_date, day_class, shift_name, time_range, shift_end",
    [
        (
            "2026-12-02T13:00:00+08:00", "2026-12-02", "白班", "白班",
            "12/02 07:30 ~ 12/02 19:30", "2026-12-02T19:30:00+08:00",
        ),
        (
            "2026-12-02T19:30:00+08:00", "2026-12-02", "晚班", "夜班",
            "12/02 19:30 ~ 12/03 07:30", "2026-12-03T07:30:00+08:00",
        ),
        (
            "2026-12-03T01:00:00+08:00", "2026-12-02", "夜班", "夜班",
            "12/02 19:30 ~ 12/03 07:30", "2026-12-03T07:30:00+08:00",
        ),
        (
            "2026-12-03T07:30:00+08:00", "2026-12-03", "白班", "白班",
            "12/03 07:30 ~ 12/03 19:30", "2026-12-03T19:30:00+08:00",
        ),
    ],
)
def test_ric_api_uses_shift_start_date_and_maps_machine_to_line(
    ric_request, now, shift_date, day_class, shift_name, time_range, shift_end
):
    handler, clock, connection = ric_request
    set_ric_response(
        clock, connection, now, [ric_row("CAPI0203", "53", date=shift_date, shift=day_class)]
    )

    handler.do_GET()

    connection.assert_called_once_with(capi_web.CENTRAL_RIC_HOST, timeout=capi_web.CENTRAL_RIC_TIMEOUT_SECONDS)
    connection.return_value.request.assert_called_once_with(
        "GET", f"{capi_web.CENTRAL_RIC_PATH}?dayTime={shift_date}", headers={"Accept": "application/json"}
    )
    handler._send_json.assert_called_once_with({
        "shiftName": shift_name,
        "timeRange": time_range,
        "shiftEndsAt": shift_end,
        "okCounts": {"CAPI02": 53},
    }, headers={"Cache-Control": "no-store"})


def test_ric_api_filters_date_shift_and_invalid_counts(ric_request):
    handler, clock, connection = ric_request
    rows = [
        ric_row("CAPI0203", "0"),
        ric_row("CAPI0203", "9", shift="晚班"),
        ric_row("CAPI0303", "9", date="2026-12-01"),
        ric_row("CAPI0403", ""),
        ric_row("CAPI0503", "1"),
        ric_row("CAPI0504", "2"),
        ric_row("AAPI0203", "9"),
    ]
    set_ric_response(clock, connection, "2026-12-02T13:00:00+08:00", rows)

    handler.do_GET()

    assert handler._send_json.call_args.args[0]["okCounts"] == {
        "CAPI02": 0, "CAPI04": None, "CAPI05": None,
    }


@pytest.mark.parametrize(
    "day_class, finished",
    [
        ("晚班", "2026-12-02T19:29:59+08:00"),
        ("白班", "2026-12-02T19:30:00+08:00"),
    ],
)
def test_ric_api_rejects_mismatched_or_expired_shift(ric_request, day_class, finished):
    handler, clock, connection = ric_request
    set_ric_response(
        clock, connection, "2026-12-02T19:29:59+08:00",
        [ric_row("CAPI0203", "53", shift=day_class)],
        finished=finished,
    )

    handler.do_GET()

    assert handler._send_json.call_args.kwargs["status"] == 409


def test_ric_api_returns_upstream_timeout(ric_request):
    handler, clock, connection = ric_request
    clock.now.return_value = datetime.fromisoformat("2026-12-02T13:00:00+08:00")
    connection.return_value.getresponse.side_effect = TimeoutError

    handler.do_GET()

    handler._send_json.assert_called_once_with(
        {"error": "RIC API 查詢逾時"}, status=504, headers={"Cache-Control": "no-store"}
    )


def test_ric_api_skips_other_factory_network(ric_request):
    handler, _, connection = ric_request
    handler._detect_central_dashboard_webserver_ip.return_value = "10.172.25.105"

    handler.do_GET()

    connection.assert_not_called()
    assert handler._send_json.call_args.kwargs["status"] == 404
