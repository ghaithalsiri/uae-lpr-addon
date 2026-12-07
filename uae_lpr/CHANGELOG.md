# Changelog

## 0.2.0
- Intel GPU acceleration via OpenVINO (new `inference_device` option, default `auto`), with
  automatic fallback to OpenVINO-on-CPU and then plain CPU. OpenVINO on CPU alone is about
  1.8x faster than before with identical reads.
- Dubai plates: a digits-only read keeps the number whole instead of inventing a numeric code.

## 0.1.0
- First release: Frigate MQTT integration, UAE plate grammar, Abu Dhabi code-box re-read,
  multi-frame voting, learning from reviews (misread memory, character confusions, learned
  plates, emirate appearance), MQTT discovery entities, review UI, custom model training tool.
