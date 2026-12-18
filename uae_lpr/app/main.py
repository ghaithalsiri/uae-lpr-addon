"""Entry point: python -m app.main"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import threading

from aiohttp import web

from .bridge import Bridge
from .config import load_settings, resolve_mqtt
from .emirate import EmirateClassifier
from .learning import Knowledge
from .processor import Processor
from .recognizer import Recognizer
from .storage import Storage


def main() -> None:
    settings = load_settings()
    logging.basicConfig(
        level=getattr(logging, str(settings.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    log = logging.getLogger("uae_lpr")
    from .health import ErrorCounter
    errors = ErrorCounter()
    logging.getLogger().addHandler(errors)  # the health watchdog counts errors
    log.info("UAE Plate Recognition %s", os.environ.get("UAE_LPR_VERSION", "dev"))
    # Third-party chatter.
    for noisy in ("open_image_models", "fast_plate_ocr", "aiohttp.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    try:
        settings.custom_model_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    storage = Storage(settings.data_dir)
    knowledge = Knowledge(max_distance=float(settings.known_plate_max_distance))
    classifier = EmirateClassifier()
    storage.load_into(knowledge, classifier, settings.known_plates or [])
    log.info("Loaded %d known plates, %d learned aliases, %d emirate samples",
             len(knowledge.known), len(knowledge.aliases), sum(classifier.counts().values()))

    # Your trained model: switched on in the Training tab (kept in the database), or
    # with the custom_model option for a model copied to /share/uae_lpr/models by hand.
    # The Training tab's model is kept in /data/models: /share is mounted read-only.
    choice = storage.get_setting("ocr")
    custom_dir = None
    if choice == "custom" and any(settings.trained_model_dir.glob("*.onnx")):
        custom_dir = settings.trained_model_dir
    elif choice == "custom" or (choice is None and bool(settings.custom_model)):
        custom_dir = settings.custom_model_dir
    recognizer = Recognizer(
        settings.ocr_model, settings.detector_model, float(settings.detector_threshold),
        str(custom_dir) if custom_dir else None,
        device=settings.inference_device, cache_dir=str(settings.data_dir / "openvino_cache"))
    vehicle_model = None
    if settings.vehicle_model:
        from .appearance import VehicleModel
        vehicle_model = VehicleModel()
        if vehicle_model.available:
            log.info("Body type and car appearance: on (CPU, once per car)")
    processor = Processor(settings, storage, knowledge, classifier, recognizer, vehicle_model)

    def backfill():
        from .vehicle import vehicle_colour
        try:
            n = storage.backfill_vehicle_colours(vehicle_colour, busy=processor.busy)
            if n:
                log.info("Measured the car colour of %d older reads", n)
        except Exception:  # noqa: BLE001
            log.exception("Measuring the colour of older reads failed")

    threading.Thread(target=backfill, name="colour-backfill", daemon=True).start()
    if processor.vehicle_model is not None:
        def backfill_appearance():
            try:
                n = processor.backfill_appearance()
                if n:
                    log.info("Learned the look of your cars from %d older reads", n)
            except Exception:  # noqa: BLE001
                log.exception("Measuring the body type of older reads failed")
        threading.Thread(target=backfill_appearance, name="appearance-backfill", daemon=True).start()
    from .notify import Notifier
    notifier = Notifier(settings.notify_entity, settings.notify_for, float(settings.notify_cooldown),
                        waha_url=settings.waha_url, waha_api_key=settings.waha_api_key,
                        waha_session=settings.waha_session, waha_chat_ids=settings.waha_chat_ids)

    def car_picture(read_id):
        path = storage.crop_path(int(read_id), "vehicle") if read_id else None
        return path.read_bytes() if path and path.exists() else None

    notifier.image_for = lambda result: car_picture(result.get("read_id"))
    notifier.latest_image = lambda: next(
        (img for r in storage.list_reads(limit=20) if (img := car_picture(r["id"]))), None)
    processor.notifier = notifier
    if notifier.enabled:
        processor.publishers.append(notifier)
        which = {"all": "every car", "others": "every car except yours", "mine": "your cars",
                 "new": "cars seen for the first time"}[notifier.notify_for]
        log.info("Notifications: %s, for %s", notifier.describe(), which)
    elif settings.waha_url or settings.waha_chat_ids:
        log.warning("WhatsApp (WAHA) needs both waha_url and waha_chat_ids")
    from .gate import GateOpener, settings_from_options
    gate = GateOpener("")
    saved = storage.get_setting("gate")
    if saved is None and (old := settings_from_options(settings.raw)):
        saved = old  # set in the 0.5.2 add-on options: now kept in the panel
        storage.set_setting("gate", saved)
        log.info("Gate settings moved from the add-on options to My cars → Gate settings")
    gate.configure(saved or {})
    # Your cars ticked in My cars, and guests whose valid pass opens the gate.
    gate.allowed = lambda: storage.gate_plates() | processor.guests.gate_keys()
    gate.notifier = notifier
    processor.gate = gate
    processor.publishers.insert(0, gate)  # first: open the gate before anything else
    if gate.enabled:
        log.info("Gate: %s opens for %d of your cars%s%s", gate.entity, len(gate.allowed()),
                 f", cameras {', '.join(gate.camera_list)}" if gate.cameras else "",
                 f", {gate.hours_text}" if gate.hours else "")
    bridge = Bridge(settings, processor, resolve_mqtt(settings))
    bridge.start()
    from .health import Watchdog
    health = Watchdog(bridge, notifier, errors, quiet_hours=float(settings.watchdog_quiet_hours or 0),
                      enabled=bool(settings.watchdog))
    processor.health = health
    health.start()
    log.info("Health watchdog: %s", "on, messages sent with your notifications" if settings.watchdog
             and notifier.enabled else "on, problems only logged (no notifications set up)"
             if settings.watchdog else "off, problems only logged")

    async def run_in_thread(fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    app = build_web(processor, run_in_thread)

    async def serve():
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "0.0.0.0", settings.web_port)
        await site.start()
        log.info("Review UI listening on :%d", settings.web_port)
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        await stop.wait()
        log.info("Shutting down")
        bridge.stop()
        await runner.cleanup()

    asyncio.run(serve())


def build_web(processor, run_in_thread):
    from .web import build_app

    return build_app(processor, run_in_thread)


if __name__ == "__main__":
    main()
