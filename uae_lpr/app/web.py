"""Review / training UI and JSON API (served through Home Assistant Ingress)."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
from aiohttp import ClientError, ClientSession, ClientTimeout, web

from .appearance import BODY_TYPES
from .bridge import camera_names
from .learning import EventVoter
from .processor import Processor
from .uae_plates import EMIRATES, UNKNOWN, Plate, is_valid_number, normalize, parse_key
from .vehicle import COLOURS

log = logging.getLogger(__name__)
IMPORT_MAX = 1024 * 1024 * 1024  # a Roboflow dataset zip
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
            offset=int(q.get("offset", 0)), colour=q.get("colour") or None,
            emirate=q.get("emirate") or None, body=q.get("body") or None)
        for r in rows:
            r["display"] = Plate(r["code"] or "", r["number"] or "", r["emirate"] or UNKNOWN).display
        return web.json_response(rows)

    @routes.get(r"/api/reads/{id:\d+}/{kind:plate|vehicle}.jpg")
    async def crop(req):
        path = p.storage.crop_path(int(req.match_info["id"]), req.match_info["kind"])
        if not path.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    def _share(read_id: int) -> tuple[str, bytes | None, dict]:
        from .share import share_image, share_text
        r = p.storage.read_details(read_id)
        if r is None:
            raise web.HTTPNotFound(text="No such read")
        plate = Plate(r["code"] or "", r["number"] or "", r["emirate"] or UNKNOWN)
        visits = p.storage.visits(plate) if plate.number else None
        pic = lambda kind: (lambda f: f.read_bytes() if f.exists() else None)(  # noqa: E731
            p.storage.crop_path(read_id, kind))
        return share_text(r, visits), share_image(pic("plate"), pic("vehicle"), plate.display), r

    @routes.get(r"/api/reads/{id:\d+}/share")
    async def share_info(req):
        text, image, r = await run_in_thread(_share, int(req.match_info["id"]))
        n = p.notifier
        chats = [c.split("@")[0] for c in (n.chats if n else [])]
        return web.json_response({
            "text": text, "image": image is not None,
            "filename": f"plate_{(r['code'] or '')}{r['number'] or r['id']}.jpg",
            "waha": bool(n and n.waha_url),
            # Only the last digits: the panel shows who "my chats" are without the numbers.
            "chats": [("…" + c[-4:]) if c.isdigit() else "group" for c in chats]})

    @routes.get(r"/api/reads/{id:\d+}/share.jpg")
    async def share_jpg(req):
        _, image, _ = await run_in_thread(_share, int(req.match_info["id"]))
        if image is None:
            raise web.HTTPNotFound(text="This read has no picture")
        return web.Response(body=image, content_type="image/jpeg",
                            headers={"Cache-Control": "no-store"})

    @routes.post(r"/api/reads/{id:\d+}/share")
    async def share_send(req):
        b = await _body(req)
        n = p.notifier
        if n is None or not n.waha_url:
            raise web.HTTPBadRequest(text="Set waha_url in the add-on options to send through WhatsApp")
        text, image, _ = await run_in_thread(_share, int(req.match_info["id"]))
        custom = str(b.get("text") or "")[:3000].strip()  # the text as you edited it
        to = str(b.get("to") or "").strip()[:60]
        ok = await run_in_thread(n.share, custom or text, image, to)
        if not ok:
            raise web.HTTPBadGateway(text=n.last_error or "Not sent")
        return web.json_response({"ok": True})

    async def _body(req) -> dict:
        try:
            return await req.json()
        except Exception:  # noqa: BLE001
            return {}

    def _save_details(key: str, b: dict) -> None:
        """Car model, colour and notes for a plate, when the body has them."""
        if not any(k in b for k in ("make_model", "colour", "notes", "body_type")):
            return
        clip = lambda k, n: " ".join(str(b.get(k) or "").split())[:n]  # noqa: E731
        body = b.get("body_type")
        body = (body if body in BODY_TYPES else "") if body is not None else None
        p.storage.set_known_details(key, clip("make_model", 60), clip("colour", 30).lower(),
                                    clip("notes", 200), body)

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
        plate = _plate_from_body(b)
        row = p.correct(int(req.match_info["id"]), plate,
                        bool(b.get("remember")), b.get("name", ""))
        if row is None:
            raise web.HTTPNotFound()
        _save_details(plate.key, b)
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
            r["look_samples"] = p.gallery.samples(r["key"])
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

    @routes.post("/api/known/details")
    async def known_details(req):
        """Name plus your details for a plate: car model, colour, notes."""
        b = await _body(req)
        key = str(b.get("key", ""))
        name = str(b.get("name", "")).strip()[:60]
        if not p.rename_plate(key, name):
            raise web.HTTPNotFound(text="Plate not found")
        _save_details(key, b)
        return web.json_response({"ok": True})

    # ------------------------------------------------------- guest passes
    @routes.get("/api/guests")
    async def guests(_):
        return web.json_response(p.guests.list())

    async def _guest(req, gid: int | None = None):
        """Add (gid None) or change a guest pass: plate, name, valid from/until (epoch
        seconds, the browser's time), opens_gate, notes."""
        b = await _body(req)
        plate = parse_key(str(b.get("plate", "")))
        if plate is None:
            raise web.HTTPBadRequest(text="Could not read the plate: use e.g. 'DXB A 12345' or 'A 12345'")
        try:
            start = float(b.get("start") or time.time())
            until = float(b["until"])
        except (KeyError, TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text="Give the time the pass ends") from exc
        args = (plate, str(b.get("name", ""))[:60], start, until,
                bool(b.get("opens_gate", True)), str(b.get("notes", ""))[:200])
        try:
            g = p.guests.add(*args) if gid is None else p.guests.update(gid, *args)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        except KeyError as exc:
            raise web.HTTPNotFound(text="Guest pass not found") from exc
        return web.json_response(g)

    @routes.post("/api/guests")
    async def add_guest(req):
        return await _guest(req)

    @routes.post(r"/api/guests/{gid:\d+}")
    async def edit_guest(req):
        return await _guest(req, int(req.match_info["gid"]))

    @routes.delete(r"/api/guests/{gid:\d+}")
    async def delete_guest(req):
        if not p.guests.remove(int(req.match_info["gid"])):
            raise web.HTTPNotFound(text="Guest pass not found")
        return web.json_response({"ok": True})

    @routes.get("/api/colours")
    async def colours(_):
        return web.json_response(COLOURS)

    @routes.get("/api/notify")
    async def notify_status(_):
        n = p.notifier
        return web.json_response({
            "enabled": bool(n and n.enabled), "target": n.describe() if n else "",
            "notify_for": n.notify_for if n else "", "sent": n.sent if n else 0,
            "last_error": n.last_error if n else "", "recent": list(n.recent) if n else []})

    @routes.post("/api/notify/test")
    async def notify_test(_):
        n = p.notifier
        if not (n and n.enabled):
            raise web.HTTPBadRequest(text="Set notify_entity or WAHA in the add-on options first")
        ok = await run_in_thread(n.send_test)
        if not ok:
            raise web.HTTPBadGateway(text=n.last_error or "Not sent")
        return web.json_response({"ok": True})

    @routes.get("/api/gate")
    async def gate_status(_):
        g = p.gate
        if g is None:
            return web.json_response({"enabled": False, "entity": ""})
        return web.json_response({**g.describe(), "cars": len(p.storage.gate_plates())})

    @routes.post("/api/gate/settings")
    async def gate_settings(req):
        from .gate import clean_settings
        g = p.gate
        if g is None:
            raise web.HTTPServiceUnavailable(text="Gate not available")
        try:
            cfg = clean_settings(await _body(req))
        except ValueError as e:
            raise web.HTTPBadRequest(text=str(e)) from e
        p.storage.set_setting("gate", cfg)
        g.configure(cfg)
        log.info("Gate settings saved: %s", cfg)
        return web.json_response(g.describe())

    @routes.get("/api/ha/gate_entities")
    async def gate_entities(_):
        try:
            return web.json_response(await run_in_thread(p.gate.list_entities))
        except (RuntimeError, OSError, ValueError) as e:
            raise web.HTTPBadGateway(text=str(e)) from e

    @routes.post("/api/known/gate")
    async def known_gate(req):
        b = await _body(req)
        key = str(b.get("key", ""))
        kp = p.knowledge.known.get(key)
        if kp is None or kp.source not in ("config", "user"):
            raise web.HTTPBadRequest(text="Only your trusted cars can open the gate")
        p.storage.set_open_gate(key, bool(b.get("on")))
        log.info("%s %s the gate", kp.name or key, "opens" if b.get("on") else "no longer opens")
        return web.json_response({"ok": True})

    @routes.post("/api/gate/open")
    async def gate_open(_):
        g = p.gate
        if not (g and g.enabled):
            raise web.HTTPBadRequest(text="Choose the gate first: My cars → Gate settings")
        ok = await run_in_thread(g.open)
        g.recent.appendleft({"ts": time.time(), "plate": "", "name": "panel", "camera": "",
                             "status": "opened" if ok else "failed",
                             "reason": "opened from the panel" if ok else g.last_error[:160]})
        if not ok:
            raise web.HTTPBadGateway(text=g.last_error)
        return web.json_response({"ok": True})

    @routes.get("/api/storage")
    async def storage_usage(_):
        return web.json_response(await run_in_thread(p.storage.storage_usage))

    @routes.post("/api/storage/clear_pictures")
    async def clear_pictures(req):
        b = await _body(req)
        res = await run_in_thread(lambda: p.storage.clear_pictures(
            max(0.0, float(b.get("days") or 0)), bool(b.get("keep_verified", True)),
            bool(b.get("keep_my_cars", True))))
        log.info("Deleted %d pictures (%.1f MB) from the panel", res["files"], res["bytes"] / 1e6)
        return web.json_response(res)

    @routes.post("/api/storage/delete_reads")
    async def delete_reads(req):
        b = await _body(req)
        res = await run_in_thread(lambda: p.storage.delete_reads(
            max(0.0, float(b.get("days") or 0)), bool(b.get("include_verified", False))))
        log.info("Deleted %d reads (%.1f MB of pictures) from the panel", res["reads"], res["bytes"] / 1e6)
        return web.json_response(res)

    @routes.get("/api/body_types")
    async def body_types(_):
        return web.json_response(BODY_TYPES if p.vehicle_model is not None else [])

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

    @routes.get("/api/health")
    async def health(_):
        if p.health is None:
            return web.json_response({"ok": True, "watchdog": False, "checks": {}})
        return web.json_response(p.health.status())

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
        car = await run_in_thread(p.describe_car, img)
        appearance = car.pop("appearance")
        out = []
        for fr in frames:
            voter = EventVoter()
            voter.add(fr)
            vote = voter.result()
            if vote is None:
                continue
            res = p.resolve(vote, fr.features, [fr], appearance)
            res.update(p._plate_details(res))  # your make and model for this plate
            res["candidates"] = [
                {"plate": c.plate.compact, "score": round(c.score, 3),
                 "emirates": sorted(c.emirate_hints), "why": c.reason}
                for c in fr.candidates[:5]]
            if fr.crop_jpeg:
                res["crop"] = "data:image/jpeg;base64," + base64.b64encode(fr.crop_jpeg).decode()
            out.append(res)
        return web.json_response({"plates": out, "car": car})

    from .training import Training
    training = Training(p)
    p.training = training

    def _bad(exc: Exception):
        return web.json_response({"error": str(exc)}, status=400)

    @routes.get("/api/dataset.zip")
    async def dataset(_):
        """The training set in fast-plate-ocr's format (see tools/train_uae_ocr.py)."""
        data = await run_in_thread(training.dataset_zip)
        return web.Response(body=data, content_type="application/zip",
                            headers={"Content-Disposition": "attachment; filename=uae_lpr_dataset.zip"})

    @routes.get("/api/training")
    async def training_summary(_):
        return web.json_response(await run_in_thread(training.summary))

    @routes.post("/api/training/upload")
    async def training_upload(req):
        reader = await req.multipart()
        field = await reader.next()
        data = await field.read(decode=False) if field else b""
        try:
            return web.json_response(await run_in_thread(training.upload, data))
        except ValueError as exc:
            return _bad(exc)

    @routes.post("/api/training/crop")
    async def training_crop(req):
        body = await req.json()
        try:
            return web.json_response(await run_in_thread(training.crop, str(body.get("token")),
                                                         list(body.get("box") or [])))
        except (KeyError, ValueError, TypeError) as exc:
            return _bad(exc.args[0] if isinstance(exc, KeyError) else exc)

    @routes.post("/api/training/samples")
    async def training_save(req):
        body = await req.json()
        try:
            sid = await run_in_thread(training.save, str(body.get("token")), int(body.get("index", -1)),
                                      body.get("emirate"), body.get("code"), body.get("number"))
        except (KeyError, ValueError, TypeError) as exc:
            return _bad(exc.args[0] if isinstance(exc, KeyError) else exc)
        return web.json_response({"ok": True, "id": sid})

    @routes.delete("/api/training/samples/{sid}")
    async def training_delete(req):
        ok = p.storage.delete_training_sample(int(req.match_info["sid"]))
        return web.json_response({"ok": ok})

    @routes.get("/api/training/image/{sid}")
    async def training_image(req):
        path = p.storage.training_path(int(req.match_info["sid"]))
        if not path.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    @routes.post("/api/training/model")
    async def training_model(req):
        files: dict[str, bytes] = {}
        reader = await req.multipart()
        while (field := await reader.next()) is not None:
            name = (field.filename or "").lower()
            data = await field.read(decode=False)
            if name.endswith(".onnx"):
                files["onnx"] = data
            elif name.endswith((".yaml", ".yml")):
                files["yaml"] = data
        try:
            return web.json_response(await run_in_thread(training.try_model, files.get("onnx", b""),
                                                         files.get("yaml", b"")))
        except ValueError as exc:
            return _bad(exc)

    @routes.post("/api/training/roboflow")
    async def training_import(req):
        """A Roboflow dataset zip (often over 64 MB): streamed to disk, then imported."""
        reader = await req.multipart()
        field = await reader.next()
        if field is None:
            return _bad("Choose the dataset zip")
        path = p.storage.data_dir / "dataset_import.zip"
        size = 0
        with open(path, "wb") as f:
            while chunk := await field.read_chunk(1 << 20):
                size += len(chunk)
                if size > IMPORT_MAX:
                    f.close()
                    path.unlink(missing_ok=True)
                    return _bad("The zip is larger than 1 GB")
                f.write(chunk)
        try:
            return web.json_response(await run_in_thread(training.start_import, path))
        except ValueError as exc:
            return _bad(exc)

    def _part_path(upload: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{16,32}", upload or ""):
            raise ValueError("Bad upload id")
        return p.storage.data_dir / f"dataset_upload_{upload}.part"

    @routes.post("/api/training/roboflow/part")
    async def training_import_part(req):
        """One piece of a dataset zip. Home Assistant's ingress refuses large uploads, so
        the panel sends the zip in pieces under 1 MB, appended here in order (``offset``
        must be the bytes received so far: a repeated piece is answered, not added twice)."""
        try:
            path = _part_path(req.query.get("upload", ""))
            offset = int(req.query.get("offset", "-1"))
        except ValueError as exc:
            return _bad(exc)
        if offset == 0:  # a new upload: clear pieces of uploads never finished
            for old in p.storage.data_dir.glob("dataset_upload_*.part"):
                if time.time() - old.stat().st_mtime > 3600:
                    old.unlink(missing_ok=True)
            path.write_bytes(b"")
        have = path.stat().st_size if path.exists() else -1
        data = await req.read()
        if have < 0:
            return _bad("This upload has expired: choose the zip again")
        if offset + len(data) <= have:
            return web.json_response({"received": have})  # already have this piece
        if offset != have:
            return web.json_response({"error": "Pieces out of order", "received": have}, status=409)
        if have + len(data) > IMPORT_MAX:
            path.unlink(missing_ok=True)
            return _bad("The zip is larger than 1 GB")
        with open(path, "ab") as f:
            f.write(data)
        return web.json_response({"received": have + len(data)})

    @routes.post("/api/training/roboflow/done")
    async def training_import_done(req):
        body = await req.json()
        try:
            part = _part_path(str(body.get("upload", "")))
            if not part.exists():
                raise ValueError("This upload has expired: choose the zip again")
            path = p.storage.data_dir / "dataset_import.zip"
            part.replace(path)
            return web.json_response(await run_in_thread(training.start_import, path))
        except ValueError as exc:
            return _bad(exc)

    @routes.delete("/api/training/roboflow")
    async def training_import_remove(_):
        try:
            return web.json_response({"removed": await run_in_thread(training.remove_imported)})
        except ValueError as exc:
            return _bad(exc)

    @routes.get("/api/training/check")
    async def training_check(_):
        return web.json_response(await run_in_thread(training.to_check))

    @routes.post("/api/training/check/{sid}")
    async def training_confirm(req):
        body = await req.json()
        try:
            await run_in_thread(training.confirm, int(req.match_info["sid"]), body.get("emirate"),
                                body.get("code"), body.get("number"))
        except (KeyError, ValueError, TypeError) as exc:
            return _bad(exc.args[0] if isinstance(exc, KeyError) else exc)
        return web.json_response({"ok": True})

    @routes.post("/api/training/model/activate")
    async def training_activate(_):
        try:
            return web.json_response({"model": await run_in_thread(training.activate)})
        except ValueError as exc:
            return _bad(exc)
        except OSError as exc:
            log.exception("Switching to the trained model failed")
            return _bad(f"Couldn't save the model: {exc}")

    @routes.post("/api/training/model/builtin")
    async def training_builtin(_):
        return web.json_response({"model": await run_in_thread(training.use_builtin)})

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

    app = web.Application(middlewares=[guard], client_max_size=64 * 1024 * 1024)
    app.add_routes(routes)
    add_live_routes(app, p)
    return app


# ------------------------------------------------------------------ live view
LIVE_MAX_SECONDS = 15 * 60  # a forgotten open page doesn't stream forever
LIVE_FPS = 5


def add_live_routes(app: web.Application, p: Processor) -> None:
    """Live camera view: Frigate's feed, passed through this add-on (the browser
    can't reach Frigate's internal address). Only the cameras this add-on is set
    up for, so it can't be used to fetch anything else from Frigate."""
    state: dict = {"session": None, "cameras": [], "fetched": 0.0, "error": ""}
    base = str(p.s.frigate_url).rstrip("/")

    def session() -> ClientSession:
        if state["session"] is None or state["session"].closed:
            state["session"] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=5, sock_read=20))
        return state["session"]

    async def frigate_cameras() -> list[str]:
        if time.time() - state["fetched"] < 60 and state["cameras"]:
            return state["cameras"]
        try:
            async with session().get(f"{base}/api/config", timeout=ClientTimeout(total=8)) as r:
                r.raise_for_status()
                state["cameras"] = sorted((await r.json(content_type=None)).get("cameras", {}))
                state["error"] = ""
        except (ClientError, asyncio.TimeoutError, ValueError) as exc:
            state["error"] = f"Frigate is not reachable at {base}: {exc.__class__.__name__}"
        state["fetched"] = time.time()
        return state["cameras"]

    async def allowed() -> list[str]:
        """Frigate's names of the cameras set in the options (all if none are set)."""
        frigate = await frigate_cameras()
        wanted = {c.lower() for c in camera_names(p.s.cameras)}
        return [c for c in frigate if not wanted or c.lower() in wanted]

    async def resolve(req) -> str:
        name = req.match_info["camera"].lower()
        for cam in await allowed():
            if cam.lower() == name:
                return cam
        raise web.HTTPNotFound(text="Unknown camera")

    def height(req) -> int:
        try:
            return min(max(int(req.query.get("h", 720)), 180), 1080)
        except ValueError:
            return 720

    async def cameras(_):
        cams = await allowed()
        return web.json_response({"cameras": cams, "error": state["error"]})

    async def latest(req):
        cam = await resolve(req)
        url = f"{base}/api/{cam}/latest.jpg?height={height(req)}&quality=80"
        try:
            async with session().get(url, timeout=ClientTimeout(total=10)) as r:
                r.raise_for_status()
                data = await r.read()
        except (ClientError, asyncio.TimeoutError) as exc:
            raise web.HTTPBadGateway(text=f"Frigate: {exc.__class__.__name__}") from exc
        return web.Response(body=data, content_type="image/jpeg",
                            headers={"Cache-Control": "no-store"})

    async def stream(req):
        cam = await resolve(req)
        bbox = "1" if req.query.get("boxes") == "1" else "0"
        url = f"{base}/api/{cam}?fps={LIVE_FPS}&height={height(req)}&bbox={bbox}"
        try:
            upstream = await session().get(url)
            upstream.raise_for_status()
        except (ClientError, asyncio.TimeoutError) as exc:
            raise web.HTTPBadGateway(text=f"Frigate: {exc.__class__.__name__}") from exc
        ctype = upstream.headers.get("Content-Type", "")
        if not ctype.startswith("multipart/x-mixed-replace"):
            upstream.release()
            raise web.HTTPBadGateway(text="Frigate did not send a live stream")
        resp = web.StreamResponse(headers={"Content-Type": ctype, "Cache-Control": "no-store"})
        await resp.prepare(req)
        until = time.monotonic() + LIVE_MAX_SECONDS
        try:
            async for chunk in upstream.content.iter_chunked(64 * 1024):
                await resp.write(chunk)
                if time.monotonic() > until:
                    break
        except (ClientError, asyncio.TimeoutError, ConnectionResetError):
            pass  # Frigate stopped or the viewer left
        finally:
            upstream.release()
        return resp

    async def close(_app):
        if state["session"] is not None:
            await state["session"].close()

    app.router.add_get("/api/live/cameras", cameras)
    app.router.add_get(r"/api/live/{camera:[A-Za-z0-9_\-]+}/latest.jpg", latest)
    app.router.add_get(r"/api/live/{camera:[A-Za-z0-9_\-]+}/stream", stream)
    app.on_cleanup.append(close)
