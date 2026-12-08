"""Review / training UI and JSON API (served through Home Assistant Ingress)."""

from __future__ import annotations

import base64
import csv
import io
import logging
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
from aiohttp import web

from .learning import EventVoter
from .processor import Processor
from .uae_plates import EMIRATES, UNKNOWN, Plate, is_valid_number, normalize, parse_key

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
INGRESS_GATEWAY = "172.30.32.2"  # Home Assistant's ingress proxy
MAX_TEST_PIXELS = 40_000_000


def _plate_from_body(body: dict) -> Plate:
    if "number" not in body:
        # Pages from 0.3.1 and older read the plate badge instead of the form and send
        # no number at all; the browser is showing a cached copy of the old page.
        raise web.HTTPConflict(text="This page is out of date. Close and reopen the "
                               "Home Assistant app (or reload the page), then try again.")
    emirate = (body.get("emirate") or UNKNOWN).upper()
    if emirate not in EMIRATES:
        emirate = UNKNOWN
    code = normalize(body.get("code", ""))
    number = normalize(body.get("number", ""))
    if not is_valid_number(number):
        raise web.HTTPBadRequest(text="Plate number must be 1-5 digits and not start with 0")
    if code and not (code.isalpha() or code.isdigit()):
        raise web.HTTPBadRequest(text="Code must be letters or a number")
    return Plate(code, number, emirate)


def build_app(processor: Processor, run_in_thread) -> web.Application:
    p = processor
    routes = web.RouteTableDef()

    version = os.environ.get("UAE_LPR_VERSION", "dev")

    @routes.get("/")
    async def index(_):
        # Never cache the page: the HA app would keep showing an old UI after updates.
        html = (STATIC / "index.html").read_text(encoding="utf-8").replace("{{VERSION}}", version)
        return web.Response(text=html, content_type="text/html", headers={
            "Cache-Control": "no-store, must-revalidate"})

    @routes.get("/api/emirates")
    async def emirates(_):
        return web.json_response(EMIRATES)

    @routes.get("/api/reads")
    async def reads(req):
        q = req.query
        rows = p.storage.list_reads(
            status=q.get("status") or None, camera=q.get("camera") or None,
            search=q.get("q") or None, limit=min(int(q.get("limit", 60)), 500),
            offset=int(q.get("offset", 0)))
        for r in rows:
            r["display"] = Plate(r["code"] or "", r["number"] or "", r["emirate"] or UNKNOWN).display
        return web.json_response(rows)

    @routes.get(r"/api/reads/{id:\d+}/{kind:plate|vehicle}.jpg")
    async def crop(req):
        path = p.storage.crop_path(int(req.match_info["id"]), req.match_info["kind"])
        if not path.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    async def _body(req) -> dict:
        try:
            return await req.json()
        except Exception:  # noqa: BLE001
            return {}

    @routes.post(r"/api/reads/{id:\d+}/confirm")
    async def confirm(req):
        b = await _body(req)
        row = p.confirm(int(req.match_info["id"]), bool(b.get("remember")), b.get("name", ""))
        if row is None:
            raise web.HTTPNotFound()
        return web.json_response({"ok": True, "status": row["status"]})

    @routes.post(r"/api/reads/{id:\d+}/correct")
    async def correct(req):
        b = await _body(req)
        row = p.correct(int(req.match_info["id"]), _plate_from_body(b),
                        bool(b.get("remember")), b.get("name", ""))
        if row is None:
            raise web.HTTPNotFound()
        return web.json_response({"ok": True, "status": row["status"]})

    @routes.post(r"/api/reads/{id:\d+}/reject")
    async def reject(req):
        p.reject(int(req.match_info["id"]))
        return web.json_response({"ok": True})

    @routes.get("/api/known")
    async def known(_):
        rows = p.storage.list_known()
        for r in rows:
            r["display"] = Plate(r["code"], r["number"], r["emirate"]).display
            r["trusted"] = r["source"] in ("config", "user")
        return web.json_response(rows)

    @routes.post("/api/known")
    async def add_known(req):
        b = await _body(req)
        if b.get("plate"):
            plate = parse_key(b["plate"])
            if plate is None:
                raise web.HTTPBadRequest(text="Could not parse plate, use e.g. 'DXB A 12345'")
        else:
            plate = _plate_from_body(b)
        p.register_plate(plate, b.get("name", ""))
        return web.json_response({"ok": True, "key": plate.key})

    @routes.post("/api/known/rename")
    async def rename_known(req):
        b = await _body(req)
        name = str(b.get("name", "")).strip()[:60]
        if not p.rename_plate(str(b.get("key", "")), name):
            raise web.HTTPNotFound(text="Plate not found")
        return web.json_response({"ok": True})

    @routes.delete(r"/api/reads/{id:\d+}")
    async def del_read(req):
        if not p.delete_read(int(req.match_info["id"])):
            raise web.HTTPNotFound(text="Read not found")
        return web.json_response({"ok": True})

    @routes.delete("/api/known")
    async def del_known(req):
        p.unregister_plate(req.query["key"])
        return web.json_response({"ok": True})

    @routes.get("/api/learning")
    async def learning(_):
        return web.json_response(p.learning_summary())

    @routes.post("/api/test")
    async def test(req):
        reader = await req.multipart()
        field = await reader.next()
        data = await field.read(decode=False)
        try:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:  # e.g. over OPENCV_IO_MAX_IMAGE_PIXELS
            img = None
        if img is None:
            raise web.HTTPBadRequest(text="Not an image (or larger than 40 megapixels)")
        if img.shape[0] * img.shape[1] > MAX_TEST_PIXELS:
            raise web.HTTPBadRequest(text="Image too large")
        frames = await run_in_thread(p.analyse_image, img)
        out = []
        for fr in frames:
            voter = EventVoter()
            voter.add(fr)
            vote = voter.result()
            if vote is None:
                continue
            res = p.resolve(vote, fr.features)
            res["candidates"] = [
                {"plate": c.plate.compact, "score": round(c.score, 3),
                 "emirates": sorted(c.emirate_hints), "why": c.reason}
                for c in fr.candidates[:5]]
            if fr.crop_jpeg:
                res["crop"] = "data:image/jpeg;base64," + base64.b64encode(fr.crop_jpeg).decode()
            out.append(res)
        return web.json_response(out)

    @routes.get("/api/dataset.zip")
    async def dataset(_):
        """Verified crops in fast-plate-ocr's training format (see tools/train_uae_ocr.py)."""
        buf = io.BytesIO()
        rows = p.storage.verified_reads()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            ocr_csv, meta_csv = io.StringIO(), io.StringIO()
            ocr_w = csv.writer(ocr_csv)
            meta_w = csv.writer(meta_csv)
            ocr_w.writerow(["image_path", "plate_text"])
            meta_w.writerow(["image_path", "emirate", "code", "number", "raw_ocr", "status", "camera"])
            for r in rows:
                path = p.storage.crop_path(r["id"], "plate")
                if not path.exists():
                    continue
                name = f"images/{r['id']}.jpg"
                zf.write(path, name)
                ocr_w.writerow([name, f"{r['code'] or ''}{r['number']}"])
                meta_w.writerow([name, r["emirate"], r["code"], r["number"], r["raw_text"],
                                 r["status"], r["camera"]])
            zf.writestr("annotations.csv", ocr_csv.getvalue())
            zf.writestr("metadata.csv", meta_csv.getvalue())
        return web.Response(body=buf.getvalue(), content_type="application/zip",
                            headers={"Content-Disposition": "attachment; filename=uae_lpr_dataset.zip"})

    # SECURITY: under the Supervisor, only Home Assistant's ingress proxy may talk
    # to us. It authenticates the user; other add-ons on the internal network
    # could otherwise call this API directly (e.g. to add a trusted plate).
    ingress_only = bool(os.environ.get("SUPERVISOR_TOKEN"))

    @web.middleware
    async def guard(req, handler):
        if ingress_only and req.remote != INGRESS_GATEWAY:
            log.warning("Refused request from %s (only Home Assistant ingress is allowed)", req.remote)
            raise web.HTTPForbidden()
        # CSRF: state-changing calls must carry a custom header, which a
        # cross-site page cannot add without a CORS preflight we never allow.
        if req.method not in ("GET", "HEAD") and req.headers.get("X-UAE-LPR") != "1":
            raise web.HTTPForbidden(text="Missing X-UAE-LPR header")
        try:
            resp = await handler(req)
        except web.HTTPException:
            raise
        except Exception:  # noqa: BLE001
            log.exception("API error on %s %s", req.method, req.path)
            return web.json_response({"error": "internal error, see the add-on log"}, status=500)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        return resp

    app = web.Application(middlewares=[guard], client_max_size=20 * 1024 * 1024)
    app.add_routes(routes)
    return app
