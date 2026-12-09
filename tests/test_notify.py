import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "uae_lpr"))

from app.notify import Notifier, format_message, wanted  # noqa: E402


def read(**kw):
    r = {"event_id": "e1", "key": "DXB|A|12345", "display": "A 12345 Dubai",
         "camera": "driveway", "known": False, "name": None, "seen_before": False,
         "arrived": time.time(), "visits_before": 0, "last_visit": None,
         "first_visit": True, "final": True}
    r.update(kw)
    return r


@pytest.fixture
def ha():
    """A fake Home Assistant API: records calls; entities in ``states`` exist."""
    calls, states = [], {"notify.waha_me"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _reply(self, code, body=b"[]"):
            self.send_response(code)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            calls.append(("GET", self.path, None, self.headers.get("Authorization")))
            self._reply(200 if self.path.removeprefix("/api/states/") in states else 404, b"{}")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(("POST", self.path, body, self.headers.get("Authorization")))
            self._reply(200 if self.path != "/api/services/notify/broken" else 500)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/api", calls, states
    srv.shutdown()


def make(ha, target="notify.waha_me", **kw):
    url, calls, _ = ha
    return Notifier(target, api=url, token="tok", settle=0, **kw), calls


def posts(calls):
    return [c for c in calls if c[0] == "POST"]


def test_format_message():
    title, msg = format_message(read(name="Car 2", known=True, first_visit=False,
                                     visits_before=4, last_visit=time.time() - 7200,
                                     make_model="Kia Picanto", plate_colour="white",
                                     body_type="car", notes="Cleaner"))
    assert title == "🚗 A 12345 Dubai · Car 2"
    assert "Kia Picanto · white · car" in msg and "📝 Cleaner" in msg
    assert "✅ Your car" in msg and "Seen 4 times before, last 2 h ago" in msg
    title, msg = format_message(read(looks_like="My car",
                                     possible=[{"plate": "B 12345"}]))
    assert title.endswith("Unknown car") and "👁 Looks like My car" in msg
    assert "🆕 First time seen" in msg and "Could be: B 12345" in msg
    assert msg.startswith("Driveway · arrived")
    _, msg = format_message(read(first_visit=False, visits_before=1, last_visit=time.time() - 90000))
    assert "Seen once before, last 1 day ago" in msg


def test_wanted():
    mine, other = read(known=True, first_visit=False), read(first_visit=False)
    assert wanted(mine, "all") and wanted(other, "all")
    assert not wanted(mine, "others") and wanted(other, "others")
    assert wanted(mine, "mine") and not wanted(other, "mine")
    assert wanted(read(), "new") and not wanted(other, "new")


def test_sends_to_notify_entity(ha):
    n, calls = make(ha)
    n(read())
    (_, path, body, auth), = posts(calls)
    assert path == "/api/services/notify/send_message" and auth == "Bearer tok"
    assert body["entity_id"] == "notify.waha_me" and body["title"].startswith("🚗 A 12345")
    assert n.sent == 1 and n.last_error == ""


def test_legacy_notify_service(ha):
    n, calls = make(ha, target="mobile_app_phone")
    assert n.send("t", "m")
    (_, path, body, _), = posts(calls)
    assert path == "/api/services/notify/mobile_app_phone" and body == {"title": "t", "message": "m"}


def test_failure_is_reported(ha):
    n, _ = make(ha, target="notify.broken")
    assert not n.send("t", "m") and "500" in n.last_error and n.sent == 0


def test_once_per_event_and_cooldown(ha):
    n, calls = make(ha, notify_for="all", cooldown_min=10)
    n(read())
    n(read())                       # same event again (a revised read)
    n(read(event_id="e2"))          # same car a minute later: cooldown
    n(read(event_id="e3", key="DXB|K|31642", display="K 31642 Dubai"))
    assert [c[2]["title"] for c in posts(calls)] == ["🚗 A 12345 Dubai · Unknown car",
                                                     "🚗 K 31642 Dubai · Unknown car"]


def test_your_car_not_sent_for_others(ha):
    n, calls = make(ha)
    n(read(known=True, name="My car"))
    assert posts(calls) == []


def test_mid_event_read_waits_for_the_revision(ha):
    url, calls, _ = ha
    n = Notifier("notify.waha_me", api=url, token="tok", settle=0.3)
    n(read(final=False, display="A 12346 Dubai", key="DXB|A|12346"))  # misread, still moving
    n(read(final=False, known=True, name="My car"))                    # revised: your car
    time.sleep(0.8)
    assert posts(calls) == []                                          # nothing for your car
    n(read(event_id="e9", final=False))
    time.sleep(0.8)
    assert len(posts(calls)) == 1


def test_disabled_and_no_token():
    n = Notifier("")
    assert not n.enabled
    n(read())  # nothing happens
    n = Notifier("notify.waha_me", token="")
    assert not n.send("t", "m") and "Home Assistant" in n.last_error
