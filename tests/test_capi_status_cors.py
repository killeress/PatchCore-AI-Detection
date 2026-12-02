from unittest.mock import Mock

from capi_web import CAPIWebHandler


class _StatusTracker:
    def __init__(self, status=None, error=None):
        self.status = status
        self.error = error

    def get_status(self):
        if self.error:
            raise self.error
        return self.status


def _handler_with_capture(tracker):
    handler = object.__new__(CAPIWebHandler)
    handler.status_tracker = tracker
    handler.db = None
    captured = {}

    def capture(payload, status=200, headers=None):
        captured.update({
            "payload": payload,
            "status": status,
            "headers": dict(headers or {}),
        })

    handler._send_json = capture
    return handler, captured


def test_api_status_allows_static_dashboard_cross_origin_read():
    handler, captured = _handler_with_capture(
        _StatusTracker({
            "server": {"running": True},
            "traffic": {},
            "stats": {},
        })
    )

    handler._handle_api_status()

    assert captured["status"] == 200
    assert captured["headers"] == {"Access-Control-Allow-Origin": "*"}
    assert captured["payload"]["server"]["running"] is True


def test_api_status_error_keeps_cors_header():
    handler, captured = _handler_with_capture(
        _StatusTracker(error=RuntimeError("status unavailable"))
    )

    handler._handle_api_status()

    assert captured["status"] == 500
    assert captured["headers"] == {"Access-Control-Allow-Origin": "*"}
    assert captured["payload"] == {
        "error": "Cannot get server status: status unavailable"
    }


def test_first_inference_route_distinguishes_no_records_from_database_failure():
    handler, captured = _handler_with_capture(None)
    handler.path = "/api/first-inference"
    handler.db = Mock()
    machines = [
        {
            "machine_no": "AAPI0703",
            "first_request_time": "2026-11-20 09:15:00.000",
            "last_request_time": "2026-12-01 14:30:00.000",
            "count": 120,
        },
        {
            "machine_no": "AAPI0503",
            "first_request_time": "2026-07-02 09:00:00.540",
            "last_request_time": "2026-11-10 18:00:00.000",
            "count": 500,
        },
    ]
    for by_machine, expected_first in ((machines, "2026-07-02 09:00:00.540"), ([], None)):
        handler.db.get_first_inference_by_machine.return_value = by_machine
        handler.do_GET()
        assert captured == {
            "payload": {"first_request_time": expected_first, "by_machine": by_machine},
            "status": 200,
            "headers": {"Access-Control-Allow-Origin": "*"},
        }

    handler.db.get_first_inference_by_machine.side_effect = RuntimeError("unavailable")
    handler.do_GET()
    assert captured["status"] == 500
    assert captured["headers"]["Access-Control-Allow-Origin"] == "*"

    handler.db = None
    handler.do_GET()
    assert captured["status"] == 503
    assert captured["headers"]["Access-Control-Allow-Origin"] == "*"
