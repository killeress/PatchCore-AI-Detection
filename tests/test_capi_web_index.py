import re
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from capi_web import CAPIWebHandler


@pytest.mark.parametrize("path,seconds", [
    ("/", 300),
    ("/?page=2&limit=20", 300),
    ("/?page=2&limit=20&auto_refresh=90", 90),
    ("/?auto_refresh=1", 60),
    ("/?auto_refresh=3601", 3600),
    ("/?auto_refresh=invalid", 300),
])
def test_index_refresh_interval_and_navigation(path, seconds):
    CAPIWebHandler.init_jinja()
    handler = object.__new__(CAPIWebHandler)
    handler.path = path
    handler.db = Mock()
    handler.db.query_paged.return_value = ([], 150)
    handler.db.get_shift_statistics.return_value = {}
    handler._send_response = Mock()

    handler.do_GET()

    status, html = handler._send_response.call_args.args
    assert status == 200
    assert f'<meta http-equiv="refresh" content="{seconds}">' in html

    expected_override = [str(seconds)] if "auto_refresh=" in path else []
    assert re.findall(r'name="auto_refresh" value="(\d+)"', html) == expected_override
    page_links = re.findall(r'href="(/\?page=[^"]+)"', html)
    assert page_links
    for link in page_links:
        assert parse_qs(urlsplit(link).query).get("auto_refresh", []) == expected_override
