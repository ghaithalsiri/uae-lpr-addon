import json
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "uae_lpr"))

from app.gate import GateOpener, in_hours, parse_hours  # noqa: E402


@pytest.fixture
def ha():
    calls = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            self.send_response(500 if body.get("entity_id") == "cover.broken" else 200)
            self.end_headers()
            self.wfile.write(b"[]")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/api", calls
    srv.shutdown()


def gate(ha, entity="cover.garage_gate", **kw):
    url, calls = ha
    g = GateOpener(entity, api=url, token="t", threaded=False, **kw)
    g.allowed = lambda: {"DXB A 12345"}
    return g, calls


def read(**kw):
    r = {"event_id": "e1", "known": True, "known_key": "DXB A 12345", "key": "DXB A 12345",
         "display": "Dubai A 12345", "name": "My car", "camera": "Driveway", "match": "exact"}
    r.update(kw)
    return r


def test_hours():
    assert parse_hours("") is None and parse_hours("nonsense") is None
    day, night = parse_hours("05:30-23:00"), parse_hours("18:00-02:00")
    at = lambda h, m=0: datetime(2026, 1, 1, h, m)  # noqa: E731
    assert in_hours(day, at(5, 30)) and not in_hours(day, at(23)) and not in_hours(day, at(3))
    assert in_hours(night, at(23)) and in_hours(night, at(1)) and not in_hours(night, at(12))


def test_opens_for_your_car(ha):
    g, calls = gate(ha)
    g(read())
    assert calls == [("/api/services/cover/open_cover", {"entity_id": "cover.garage_gate"})]
    assert g.opened == 1 and g.recent[0]["status"] == "opened"
    g(read())  # the same visit again (a revised read): once
    assert len(calls) == 1


@pytest.mark.parametrize("entity,path", [
    ("switch.gate", "/api/services/switch/turn_on"), ("button.gate_open", "/api/services/button/press"),
    ("lock.gate", "/api/services/lock/unlock"), ("script.open_gate", "/api/services/script/turn_on")])
def test_entity_domains(ha, entity, path):
    g, calls = gate(ha, entity)
    assert g.open() and calls[0] == (path, {"entity_id": entity})


def test_never_for_other_cars(ha):
    g, calls = gate(ha)
    g(read(known=False, known_key=None, event_id="a"))         # not trusted: silent
    g(read(known_key="DXB B 12345", event_id="b"))             # trusted, not ticked
    assert calls == [] and [x["reason"] for x in g.recent] == [
        "this car isn't switched on for the gate (My cars)"]


def test_rules(ha):
    g, calls = gate(ha, cameras=["camera.driveway"], strict=True, cooldown=60)
    g(read(camera="backyard", event_id="a"))
    g(read(match="number", event_id="b"))
    assert calls == []
    assert "gate_cameras" in g.recent[1]["reason"] and "gate_strict" in g.recent[0]["reason"]
    g(read(event_id="c"))
    g(read(event_id="d"))  # straight after: cooldown
    assert len(calls) == 1 and "s ago" in g.recent[0]["reason"]


def test_failure_and_bad_entity(ha):
    g, _ = gate(ha, "cover.broken")
    g(read())
    assert g.recent[0]["status"] == "failed" and "500" in g.last_error
    bad = GateOpener("light.porch")
    assert not bad.enabled and "light.porch" in bad.describe()["error"]
    assert not GateOpener("").enabled


def test_tells_you_when_it_opened(ha):
    class N:
        enabled, sent = True, []

        def send(self, title, message):
            self.sent.append((title, message))
    g, _ = gate(ha)
    g.notifier = N()
    g(read())
    assert g.notifier.sent[0][0] == "🚪 Gate opened" and "My car" in g.notifier.sent[0][1]
