# UAE Plate Recognition: a Home Assistant add-on for Frigate

Self-learning licence plate recognition for **UAE plates**. It reads plates from your Frigate
cameras and returns the emirate, the category code and the number (`Dubai A 12345`,
`Abu Dhabi 14 52731`, `Sharjah 3 77120`). It learns from every read you confirm or correct.

* Runs locally: on an Intel iGPU through OpenVINO, or on the CPU (about 40–110 ms per frame
  on x86). No cloud and no subscription. A Coral stays free for Frigate.
* Understands the UAE plate grammar: letter codes, Abu Dhabi and Sharjah numeric codes, and
  1–5 digit numbers. It also re-reads the white-on-red category box that generic models skip.
* Learns your cameras: remembers misreads and character confusions, matches against plates
  it has seen before, and learns each emirate's plate appearance.
* Optional training tool for a UAE-specific OCR model that also predicts the emirate.
* Home Assistant entities (`sensor`, `image`, `event`) through MQTT discovery, and the Frigate
  sub label is set to the plate or the owner's name.
* Review and training UI in the HA sidebar (Ingress).

## Screenshots

**Review.** Confirm, fix or reject each read. Every answer teaches the recogniser.

![Review tab](docs/images/review.png)

**Fixing a read.** Set the emirate, code and number, and optionally make it a trusted plate.

![Fixing a read](docs/images/review_fix.png)

**Plates.** Trusted plates (yours, used for gates) and learned plates (used only to correct spelling).

![Plates tab](docs/images/plates.png)

**Learning.** Accuracy over time, emirate samples, learned character confusions, and the
training dataset download.

![Learning tab](docs/images/learning.png)

<sub>Screenshots use synthetic test plates.</sub>

## Install

**As an add-on repository (recommended):**

1. In Home Assistant, go to **Settings → Add-ons → Add-on Store → ⋮ → Repositories** and
   add `https://github.com/ghaithalsiri/uae-lpr-addon`.
2. Install **UAE Plate Recognition**. The first build takes a few minutes because the
   models are baked into the image. Set `frigate_url` and `cameras`, then start it.

**As a local add-on:** copy the `uae_lpr` folder into `/addons/` on your HA host (Samba or
SSH add-on). Then go to **Add-on Store → ⋮ → Check for updates → Local add-ons**.

**Home Assistant Container (no Supervisor):** use `docker-compose.yml`.

Requirements: Frigate with MQTT enabled, and the Mosquitto broker add-on (detected
automatically).

See [`uae_lpr/DOCS.md`](uae_lpr/DOCS.md) for options, entities and camera tips, and
[`examples/automations.yaml`](examples/automations.yaml) for a gate-opening automation.

## Layout

```
uae_lpr/                 the add-on
  config.yaml            add-on manifest and options schema
  Dockerfile             python:3.12-slim + models baked in
  app/
    uae_plates.py        UAE plate grammar, OCR-to-candidates
    learning.py          confusion model, misread memory, known-plate matching, voting
    emirate.py           visual emirate classifier (kNN on colour and layout)
    recognizer.py        plate detector + OCR (fast-alpr), Abu Dhabi code-box re-read
    processor.py         per-event pipeline, publishing, learning from reviews
    bridge.py            Frigate MQTT/HTTP in, HA MQTT discovery out
    storage.py           SQLite + crops in /data
    web.py, static/      review UI and API
tools/train_uae_ocr.py   train a UAE OCR model from your verified reads
tests/                   pytest suite
```

## Development

```bash
pip install -r requirements-dev.txt
pytest
```
