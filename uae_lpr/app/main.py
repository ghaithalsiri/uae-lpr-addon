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

    def backfill():
        from .vehicle import vehicle_colour
        try:
            n = storage.backfill_vehicle_colours(vehicle_colour)
            if n:
                log.info("Measured the car colour of %d older reads", n)
        except Exception:  # noqa: BLE001
            log.exception("Measuring the colour of older reads failed")

    threading.Thread(target=backfill, name="colour-backfill", daemon=True).start()

    recognizer = Recognizer(
        settings.ocr_model, settings.detector_model, float(settings.detector_threshold),
        str(settings.custom_model_dir) if settings.custom_model else None,
        device=settings.inference_device, cache_dir=str(settings.data_dir / "openvino_cache"))
    vehicle_model = None
    if settings.vehicle_model:
        from .appearance import VehicleModel
        vehicle_model = VehicleModel()
        if vehicle_model.available:
            log.info("Body type and car appearance: on (CPU, once per car)")
    processor = Processor(settings, storage, knowledge, classifier, recognizer, vehicle_model)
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
    processor.notifier = Notifier(settings.notify_entity, settings.notify_for,
                                  float(settings.notify_cooldown))
    if processor.notifier.enabled:
        processor.publishers.append(processor.notifier)
        log.info("Notifications: %s, for %s cars", settings.notify_entity, processor.notifier.notify_for)
    bridge = Bridge(settings, processor, resolve_mqtt(settings))
    bridge.start()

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
