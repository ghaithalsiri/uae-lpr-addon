# UAE Plate Recognition

Reads UAE licence plates from your Frigate cameras and returns the **emirate**, **category
code** and **number** (for example `Dubai A 12345` or `Abu Dhabi 14 52731`). It gets
better the more you use it.

## How it works

```
Frigate (MQTT events) ──► frame from Frigate API ──► plate detector + OCR (ONNX, CPU)
                                                         │
          Frigate's own LPR text (optional) ─────────────┤
                                                         ▼
             UAE plate grammar ─► known/learned plate matching ─► multi-frame vote
                                                         │
        emirate: format rules + plate design + visual kNN (+ custom model)
                                                         ▼
       Home Assistant entities / events (MQTT)  •  Frigate sub label  •  review UI
```

* **UAE grammar.** Raw OCR such as `8I2345` or `1412345` is turned into valid UAE
  candidates: a letter code (Dubai, Ajman, UAQ, RAK, Fujairah), a numeric code (Abu Dhabi
  1–50, Sharjah 1–4), and a 1–5 digit number that never starts with 0. Lookalike characters
  are fixed by position (`O`→`0` in the number, `8`→`B` in a letter code).
* **Abu Dhabi code box.** Generic models often skip the white-on-red category box. When a
  read has no code, the add-on rebuilds the plate as dark-on-light text and reads it again.
* **Small code letter (Dubai-style plates).** Generic models read the big number and skip
  the small letter under the emirate name, more so on a tilted plate. When only a number is
  read, the plate is straightened, the letter left of the number is enlarged and read again
  beside the number. It is used only when the re-reads agree and are confident.
* **Voting.** Several frames per vehicle are read and the strongest result wins. Frigate's
  built-in LPR text (0.16+) counts as extra evidence.
* **Fast publishing for gates.** A registered plate is published on the first frame. An
  unknown plate is published once 3 frames agree. If later frames change the result, a
  correction is published.

## What it learns

Open the **UAE Plates** panel in the sidebar. Each read has three buttons: **✓ Correct**,
**✎ Fix**, and **✗ Not a plate**. **🗑 Delete** (tap twice) removes a read and its
pictures without teaching anything. Each answer feeds four kinds of learning:

| What | Effect |
|---|---|
| Misread memory | If the camera produces the same wrong text again, it is fixed straight away. |
| Character confusions | Letters this camera often mixes up (e.g. `B`↔`8`) become cheaper to correct when matching. |
| Learned plates | Every plate you verify is used to correct later reads of the same car. |
| Emirate appearance | The colour and layout of each emirate's plates are learned from crops you verify. With self-training on, confident matches of registered plates add samples too. |

The format rules decide when the emirate is certain: a two-letter code is always Dubai,
and code 21 is always Abu Dhabi. In the ambiguous cases (a numeric code 1–4 could be Abu
Dhabi or Sharjah; a single letter could be any of five emirates), the learned appearance
decides:

1. **Plate design (built in).** Ajman plates have red "AJMAN" writing and Abu Dhabi plates a red
   logo; no other emirate's plate has red on it. So red on the plate means Ajman for a letter
   code and Abu Dhabi for a number code, from the very first car. If the code wasn't read,
   the red shape decides: a compact logo is Abu Dhabi, a wide word Ajman. Only red on the plate itself
   counts (a red car does not), the picture is white-balanced first (street lights do not
   count), and most of the event's frames must agree. Shown as `emirate via plate-design`.
2. **Learned appearance.** For the black-on-white designs (Dubai, Sharjah, Umm Al Quwain,
   Ras Al Khaimah, Fujairah) the add-on learns from the plates you confirm. It starts once
   you have confirmed plates of at least two emirates, and never overrides red on the plate.
3. Otherwise the emirate is `UNK`, unless you set `default_emirate`.

The Learning tab shows each emirate's long and short plate design next to its sample count.
Night (infrared) pictures have no colour, so step 1 only helps in daylight.

### Training your own UAE OCR model (optional, strongest)

Everything is in the **Training** tab:

1. **Training pictures.** The reads you confirmed or corrected, the newest full reads of your
   registered plates, and camera photos you upload in the tab. The add-on finds the plates in a
   photo; check and save each one, or drag a box around a plate it missed. About 300 pictures
   make a good model.
   **Add a public UAE dataset** imports a Roboflow dataset exported as **YOLOv8** zip whose
   classes mark the emirate, `Plate Code` and `Plate Number` (e.g. UAE Car Plates on Roboflow
   Universe, CC BY 4.0). The add-on reads each plate (at several widths, the code enlarged beside
   the number); plates whose reads agree are added, the others wait in the tab to be checked.
   A dataset whose boxes mark only whole plates is refused: it has no text to learn from.
2. **Download the training set** (`uae_lpr_dataset.zip`). About one plate in seven is marked
   for testing (`split` = `val` in `metadata.csv`) and never trained on.
3. **Train** on Google Colab with `notebooks/train_uae_ocr.ipynb` (the tab links to it; free
   GPU, about 1–2½ hours), or on a PC:
   `pip install "fast-plate-ocr[train,onnx]==1.1.0"` then
   `python tools/train_uae_ocr.py uae_lpr_dataset.zip --out uae_model`. It adds generated UAE
   plates, trains an OCR model that also predicts the emirate, and exports `uae_ocr.onnx` and
   `uae_ocr_plate_config.yaml`.
4. **Upload both files** in the tab. Both models read the test pictures and the scores are shown
   side by side. **Switch to the trained model** takes effect at once and is kept across
   restarts; **Back to the built-in model** undoes it.

#### Training on free Google Colab, step by step

Colab's free plan is enough: no payment card, only a Google account. It has daily GPU limits;
one training run fits easily.

1. In the add-on's **Training** tab, press **⬇ Download the training set** and save
   `uae_lpr_dataset.zip` (on a phone it goes to Downloads/Files).
2. Press **Open the training notebook in Google Colab ↗** and sign in with your Google account.
   A computer is easiest; a phone works in the browser in desktop mode.
3. **Runtime → Change runtime type → T4 GPU → Save.** Without this, training takes hours.
4. **Runtime → Run all.** Colab says the notebook isn't from Google: press **Run anyway**.
5. The first cells install the trainer (2–4 minutes) and print **✅ GPU ready**. If it prints
   **⚠️ No GPU found**, do step 3 again and **Run all** again.
6. At **Upload the training set**, press **Choose Files** and pick `uae_lpr_dataset.zip`.
7. Training runs, printing one line per epoch (about 1–2½ hours; it stops early when the
   model stops improving; each epoch about 90 s on the T4). Keep the tab open and click in it
   now and then: Colab disconnects idle tabs, and the trained model is lost with the session.
8. When it ends, the browser downloads `uae_ocr.onnx` and `uae_ocr_plate_config.yaml`. If it
   asks, allow several downloads. Or open the 📁 folder icon on the left, `uae_model`, and
   download both files from the ⋮ menu.
9. Back in **Training**, at step 3 choose both files together and wait for the scores. Switch
   only if your model reads more test plates exactly than the current one.

**Public datasets straight into Colab:** datasets that box every character of a plate hold each
plate's text, so they need no checking. In the notebook's step 2, paste their Roboflow Universe
links (ending in `/dataset/<version>`) in `DATASETS` and give your free Roboflow API key when asked
(roboflow.com → Settings → API Keys). `USE_ADDON_SET = True` adds your add-on's training set too
(recommended: it holds the test plates). Datasets without per-character boxes are skipped.

If Colab says you have reached a usage limit, try again the next day. Your pictures are
deleted when the Colab session ends (**Runtime → Disconnect and delete runtime** ends it now).

The model you switch to in the Training tab is kept with the add-on's own data (and its backups).
The `custom_model` option still works for a model copied to `/share/uae_lpr/models/` by hand;
a choice made in the Training tab takes precedence.

## Home Assistant entities

Created automatically through MQTT discovery under the device **UAE Plate Recognition**:

| Entity | Content |
|---|---|
| `sensor.uae_lpr_last_plate` | Last plate, e.g. `Dubai A 12345`. Attributes: `emirate`, `code`, `number`, `confidence`, `known`, `seen_before`, `name`, `camera`, `event_id`… |
| `sensor.uae_lpr_<camera>_plate` | The same, per camera |
| `image.uae_lpr_last_plate_image`, `image.uae_lpr_<camera>_plate_image` | Plate crop |
| `event.uae_lpr_plate` | Fires `known_plate`, `seen_before` or `unknown_plate` with all attributes |

The raw JSON is also published on `uae_lpr/detection`.

* `known: true` means only plates you registered yourself (in the options or the **Plates**
  tab). **Use this for gates and alarms.**
* A plate with a valid **guest pass** is also `known: true`, with `guest: true` and
  `guest_until` (seconds since 1970). An automation that should only open for your own cars
  checks `guest` too; the built-in gate opens for a guest only if the pass is ticked
  **🚪 Opens the gate**.
* `seen_before: true` also covers plates the add-on learned from your reviews. It is
  useful for "visitor is back" notifications, but it is never trusted.

### Two cars with the same number

UAE plates with the same number and different codes are common in one family (for example
`A 12345` and `B 12345`). Cameras often miss the small code letter, especially at night.
When only the number is read and more than one registered plate has that number, the add-on
**doesn't guess**:

* `known` is `false`, `seen_before` is `true`, and `name` lists both, e.g. `My car (A) or Car 2 (B)`.
* The `possible` attribute lists the candidate plates.
* Learned misreads and near misses without a code letter (`12345`, `62345`) never pick one
  of them, even after you corrected such a read to one of the plates.

A read that includes the code is matched normally.

**Telling them apart by their look** (`vehicle_model: true`): once each of the cars has at
least two pictures the add-on has learned (from reads you confirmed, or reads of the full
plate), a number-only read picks the car that it clearly looks like. The result then has
`match: appearance` and `known: true`: the same proof as a `number` match (the exact number
was read), plus the car looking like that one and clearly not like your other car. If the
car looks like neither, or both, the add-on still doesn't guess. A wrong pick can only swap
your two cars' names, never trust a stranger's car.

## Options

| Option | Default | Notes |
|---|---|---|
| `frigate_url` | `http://ccab4aaf-frigate:5000` | Frigate add-on API. The full-access variant is `http://ccab4aaf-frigate-fa:5000`. |
| `cameras` | all | Frigate camera names to process (`driveway`; `camera.driveway` also works) |
| `labels` | car, motorcycle, bus, license_plate | |
| `image_source` | `latest` | `snapshot` uses Frigate's best snapshot instead |
| `max_frames_per_event` / `min_frame_interval` | 8 / 0.7 s | CPU vs. accuracy |
| `clear_read_confidence` | 0.7 | While a car is still arriving, its plate is published (gate, notification, MQTT) only once one read of it is at least this sure, so a far, blurry read is not decided on: the add-on keeps taking pictures as the car comes closer. If the plate never gets clearer (a car that stops far away), the best read is used after `follow_car_seconds` + 5 seconds or when the car leaves. `0` = decide on the first read (fastest) |
| `follow_car_seconds` | 10 | Until a new car's plate is read, take a picture every `min_frame_interval` for this long instead of waiting for Frigate's next update (Frigate sends few while a car moves slowly). `0` = only on Frigate's updates |
| `min_confidence` | 0.55 | Reads below this are only kept for review |
| `known_plate_max_distance` | 1.0 | About one wrong character is tolerated when matching a plate. Near misses count only as `seen_before`, never `known` |
| `default_emirate` | – | e.g. `DXB` if most cars you see are from Dubai |
| `inference_device` | `auto` | `auto`, `intel_gpu`, `openvino_cpu` or `cpu`; falls back automatically |
| `ocr_model` | `cct-s-v2-global-model` | `cct-xs-…` is roughly 3× faster (Raspberry Pi) and less accurate |
| `vehicle_model` | `true` | Body type and car appearance: a small model runs once per car on the CPU (about 10–40 ms, after the plate is published, so it never delays the gate). Turn off on very slow machines |
| `keep_days` | `30` | Unverified reads older than this are deleted. Verified reads, and the newest 30 exact reads of each plate (they teach your cars' look), are kept |
| `picture_days` | `0` | Delete saved pictures older than this (0: keep them as long as the read). See [Storage and pictures](#storage-and-pictures) |
| `notify_entity` | – | A notify entity or service to message for each car, e.g. `notify.waha_me` (WhatsApp) or `notify.mobile_app_phone`. Empty: no notifications. See [Notifications](#notifications) |
| `notify_for` | `others` | `others` (every car except your trusted plates), `all`, `mine` or `new` (plates seen for the first time) |
| `notify_cooldown` | `10` | Minutes before the same plate is notified again |
| `waha_url` | – | Your WAHA add-on, e.g. `http://xxxxxxxx-waha:3000`, to send WhatsApp messages **with the car's picture**. See [Notifications](#notifications) |
| `waha_api_key` | – | WAHA's API key (`X-Api-Key`) |
| `waha_session` | `default` | The WAHA session to send from |
| `waha_chat_ids` | – | Who gets them: `971501234567@c.us`, a phone number (`+971 50 123 4567`) or a group (`…@g.us`) |
| `watchdog` | `true` | Send a message (with your notifications) when the add-on stops working, and when it recovers. See [Health watchdog](#health-watchdog) |
| `watchdog_quiet_hours` | `24` | Warn when Frigate sends no car events for this many hours. `0` turns this check off |
| `known_plates` | – | `- plate: "DXB A 12345"` / `name: "My car"`. You can also add, rename and remove plates in the **Plates** tab; a name changed there wins over the one here |
| `mqtt_*` | auto | Leave empty to use the Mosquitto add-on |

## Hardware: Intel mini PC with Quick Sync and a Coral

The common setup splits the work like this:

| Hardware | Used by | For |
|---|---|---|
| **Google Coral** | Frigate | Object detection (cars, people) |
| **Intel iGPU, video decode** (Quick Sync) | Frigate | Decoding camera streams |
| **Intel iGPU, compute** (OpenVINO) | this add-on | Plate detection and OCR |

* `inference_device: auto` (the default) uses the Intel iGPU through OpenVINO when
  `/dev/dri/renderD128` exists. If the GPU can't run a model, it tries the GPU in FP32,
  then the detector on the CPU with OCR on the GPU (`openvino-cpu+gpu`). It then falls back to OpenVINO on the
  CPU, which is about 1.8× faster than plain CPU with identical reads, and then to plain CPU.
  The **Learning** tab and the add-on log show which device is in use
  (`Running models on: openvino-gpu`).
* The **Coral stays with Frigate.** An Edge TPU serves one program at a time, and Frigate
  needs it. These plate models are not compiled for the Edge TPU either.
* Sharing the iGPU with Frigate's Quick Sync decoding is fine: they use different parts of
  the chip.
* On the first start with the GPU, OpenVINO compiles the models, which takes 10–60 s. The
  result is cached in `/data/openvino_cache`, so later starts are fast.

A matching Frigate configuration:

```yaml
detectors:
  coral:
    type: edgetpu
    device: usb        # or: pci for an M.2 / PCIe Coral
ffmpeg:
  hwaccel_args: preset-vaapi   # Intel Quick Sync decoding
mqtt:
  enabled: true
  host: core-mosquitto
```

## Camera tips

* The plate should be at least about 100 px wide in the image Frigate serves (the detect
  stream). For a gate or driveway, a camera dedicated to LPR with a narrow field of view
  works best.
* Frigate 0.16+ with `lpr: enabled: true` attaches `license_plate` boxes to cars. The add-on
  then OCRs that box directly, which helps a lot on low-resolution streams.
* At night, IR-lit plates read well. Avoid motion blur with a fast shutter if your camera
  allows it.

## My cars

The **My cars** tab shows each of your trusted plates (the ones that publish `known: true`)
as a card: the car's latest picture, the plate, its name, make and model, colour, body type
and notes, its last visit (arrival, departure and camera), how many visits, and whether the
appearance model has learned its look yet (*recognised by look* from 2 pictures).

* **✎ Edit**: change the name, make and model, colour, body type and notes. They show on
  every read of that car, in notifications and in Home Assistant.
* **＋ Add a car**: register a plate as yours, with its name, make and model and colour.
  Ticking **My car (trusted)** when you fix a read does the same.
* **Remove**: the plate is no longer trusted. Its reads are kept.
* Click the visits to see every visit of that car.

The **Plates** tab still lists every plate, yours and the ones learned from verified reads.

## Car details, colour and search

* **Your details:** tap **✎ Fix** on any read in Review or History, or **✎ Edit** on a
  plate in **Plates**, to set its name, make and model (e.g. `Toyota Land Cruiser`), colour
  and notes (driver, company...). The details belong to the plate, so every read of it,
  old and new, shows them. The make and model aren't recognised from the picture; you
  enter them once per plate.
* **Measured colour:** the colour of every car is measured from its picture: white,
  silver, grey, black, red, orange, yellow, gold, green, blue, purple or brown. It is
  approximate (white in shade can show as silver) and is not measured at night, as
  infrared pictures have no colour. A colour you entered for a plate always wins.
  Reads saved before 0.3.16 get their colour measured from their car picture when the
  add-on starts.
* **Search:** the search box in Review and History finds the plate, the OCR text, the
  name, the model, the colour and your notes. The **colour** and **emirate** filters
  narrow it down, e.g. every red car, or every Abu Dhabi plate.
* **Home Assistant:** each result also carries `vehicle_colour` (measured), and for your
  plates `make_model`, `plate_colour` and `notes`, for use in automations and
  notifications.

## Arrival, departure and visits

Each read keeps when the car **arrived** (the start of its Frigate event) and when it
**left** (the end of the event). The **Visits** tab lists every car day by day with its
arrival, departure and how long it stayed (tick *only my cars* for your own cars), and each
card shows `Arrived 10:42 → left 11:30 (48 min)`. A car that is still parked has no
departure yet: Frigate ends its event when it drives away. Reads from before 0.4.0 have no
departure either.

The **Seen** column in **Plates** shows how many times each plate was read and when it was
last seen; click it to open that plate's visits. Home Assistant gets, with each read:

* `arrived`: the arrival time (Unix time).
* `visits_before` and `last_visit`: earlier reads of this plate and the last one's time.
* `first_visit`: `true` the first time a plate is seen, for "new car at the gate" alerts.

## Body type and appearance

With `vehicle_model: true` (the default) a small image model (MobileNetV2) runs **once per
car**, on the CPU, on the car picture. It doesn't run on every frame and doesn't use the
GPU or the Coral, so Frigate isn't slowed down. It gives:

* **Body type:** car, SUV, pickup, van, bus, truck or motorcycle. It is approximate: the
  model knows few car shapes, so some SUVs show as `car` or `van`. Set the right type for
  a plate in the **✎ Fix** form or the plate's **✎ Edit**: it then wins over the detected one. Filter by it in Review and History;
  Home Assistant gets `body_type`.
* **Your cars' look:** it learns what each of your cars looks like from your confirmed and
  exact reads (two pictures are enough to start, up to 30 are kept). It is used to tell two
  of your cars with the same number apart (see *Two cars with the same number*), and Home
  Assistant gets `looks_like`: which of your cars this one looks like, for information
  only (`known` never depends on it alone).

Where to see it:

* **Learning → Your cars by their look:** each of your cars with the number of pictures
  learned; from 2 it shows *recognised*.
* **On a read:** a green **recognised by look** chip when the look decided between two of
  your cars with the same number, or *👁 looks like My car* when the car looks like one of
  yours (shown only when it adds something, e.g. on a read whose plate wasn't matched).
* **Home Assistant:** `match: appearance` and `looks_like`.
* **Test image tab:** upload a picture of a car to try it. It shows the car's colour and
  body type, which of your cars it looks like (with the similarity to each), and the make
  and model: from the plate's details when the plate is read, otherwise from the car it
  looks like. Nothing is saved or learned from a test.

After an update, reads saved by older versions are measured once from their saved car
pictures, in the background and slowly, so your confirmed reads teach it straight away.

## Notifications

The add-on sends a short message for each car, in one of two ways (or both):

* **WhatsApp with the car's picture**, straight through the
  [WAHA](https://waha.devlike.pro) API: set `waha_url`, `waha_api_key` and `waha_chat_ids`.
  The picture is the car as the add-on saved it (the same one as in History), and the
  details are its caption.
* **Text to any Home Assistant notify entity or service**: set `notify_entity`, for example
  `notify.waha_me` from the
  [WhatsApp integration](https://github.com/sebastian-greco/home-assistant-whatsapp) or the
  Home Assistant app (`notify.mobile_app_phone`). With WAHA set up too, this is the
  fallback: if the picture can't be sent, the text goes here with a warning.

```yaml
waha_url: http://xxxxxxxx-waha:3000
waha_api_key: YOUR_WAHA_API_KEY
waha_chat_ids:
  - "971501234567@c.us"
notify_entity: notify.waha_me          # optional text fallback
notify_for: others
```

The WAHA URL is the add-on's hostname as Home Assistant shows it on the WAHA add-on page
(add-ons reach each other by that name). A message looks like:

```
🚗 Dubai K 31642 · Unknown car
Driveway · arrived 18:42
Kia Picanto · white · car
🆕 First time seen
```

Your own cars show their name, make and model, notes and *✅ Your car (trusted)*; a car
seen before shows how often and when it was last here.

* **One message per car visit.** A read made while the car is still moving waits a few
  seconds for Frigate's better frames, so a misread corrected a moment later isn't sent,
  and the same plate isn't sent again within `notify_cooldown` minutes.
* **Which cars:** `notify_for: others` (the default) is every car except your trusted plates,
  `all` every car, `mine` only your trusted plates, `new` only plates never seen before.
* **Test it:** the **Learning** tab shows where notifications go and how many were sent, the
  last error if one failed, and a **Send test** button (with WAHA it sends the picture of the
  last car read). **Last cars and what was sent** lists each car and why it was or wasn't
  sent (your car with `notify_for: others`, the cooldown, no plate read, or WAHA's error);
  the add-on log has the same lines (`Notification sent`, `Notification skipped`).
* **Unsure reads are sent too**, marked *⚠️ Unsure read: check it in Review*: a car did
  arrive even if its plate wasn't read well. It is sent `follow_car_seconds` + 5 seconds
  (15 s by default) after the car was seen, without waiting for the car to leave: a car
  that parks never ends its event. If a later picture reads the plate well, the plate is
  still published (the gate, MQTT), but no second message is sent for the same visit.
  A car whose plate wasn't read at all isn't sent.
* The add-on calls Home Assistant through the Supervisor, so no token is needed. Messages
  sent through `notify_entity` are text only; use WAHA for the picture. For other conditions
  (only at night, only when away), use an automation on the `event` entity instead (see [Home Assistant entities](#home-assistant-entities)).

### Sharing a read

**📤 Share** on a read (Review and History) opens the message to send: the plate, name, make
and model, colour, body type, your notes, the camera and time it came (and left), how often
it was seen and how sure the read is. You can edit the text before sending. The picture is
the plate, enlarged and with the plate written under it (the car's picture if there is no
plate picture). Ways to send it:

* **📱 Share… (WhatsApp)**: your phone's share sheet, with the picture and the text (the text
  is also copied, for apps that drop it with a picture: paste it). Shown only where the
  browser can share files: a phone browser on an `https` address. The Home Assistant app on
  Android can't, so use WAHA there.
* **Send to My chats** / **Send with picture** to a number you type: straight through WAHA
  (needs `waha_url`; *My chats* are your `waha_chat_ids`). A number can be written as
  `+971 50 123 4567`, `050 123 4567` (a UAE mobile), another country's number with its
  country code, or a chat id (`…@c.us`, `…@g.us` for a group).
* **Copy text**, **⬇ Picture** (download) and **WhatsApp, text only** (opens WhatsApp with
  the text) work everywhere.

## Live view

The **Live** tab shows each camera set in `cameras` live from Frigate (5 frames a second,
720p), with the last plate read on it underneath. The picture passes through the add-on,
so it works in the Home Assistant app away from home too. Tick *show Frigate's boxes* to
see what Frigate is tracking. If the stream can't stay open, it switches to one picture a
second; after 15 minutes it stops, so a forgotten page doesn't keep streaming. Leaving the
tab or the app stops it straight away.

## Opening a gate

The add-on can open a gate, garage door or barrier for your cars by itself, with no
automation to write. It is set up in the panel, not in the add-on options:

1. Open **My cars** and press **Set up the gate** (later: **⚙ Gate settings**).
2. **Gate to open**: pick it from your Home Assistant entities. The list shows your covers,
   switches, lights, buttons, locks, scripts and input booleans by name, gates and garage
   doors first, with a search box. A cover is opened, a switch, light, script or input boolean
   turned on, a button pressed, a lock unlocked (never toggled: a toggle would close a gate
   that is already open).
   **Then turn it off again after** (switches, lights, input booleans):
   * *never (leave it on)* when the device turns itself off, e.g. a KNX actuator with a
     staircase or pulse function that gives the gate controller one press and switches off;
     an extra "off" from the add-on could count as a second press there;
   * a short time (½–10 seconds) when the add-on should let go of the "button" itself, e.g. a
     relay that stays on until it is turned off.
3. **Cameras**: tick the camera facing the gate, from the cameras the add-on watches
   (`cameras` in the options). None ticked: any camera.
4. **When**: *Any time*, or *Only from* … *to* … in 12-hour time (e.g. 5:00 AM to 11:30 PM;
   6:00 PM to 2:00 AM passes midnight).
5. **Rules**: *Only when the full plate is read*, *Send me a message each time the gate
   opens*, and how long to wait before opening again (keep it at a minute or more for a
   press-style gate, so a second car right behind doesn't press it again).
6. **Save**, then tick **🚪 Opens the gate** on each car that may open it. Cars are off until
   you tick them.

The settings are saved in the add-on's data, so they survive restarts and updates. If you set
`gate_entity` in the 0.5.2 add-on options, it is carried over once.

The gate opens only when **all** of these hold:

* the read is one of your trusted cars (`known: true`): the plate was really read, never a
  near miss (`A 12346` doesn't open it for `A 12345`);
* your plate lies on the car Frigate is following (not your car parked beside it), and, while
  a trained model reads the plates, the built-in model reads its number in the same picture
  too;
* that car is ticked in My cars;
* the camera is one of the gate cameras (if any are ticked), and it is within the hours (if set);
* with *full plate only*, the code and number were both read (without it, the exact number
  alone also opens it when only one of your cars has that number, or the car's look decided
  between two of your cars);
* it wasn't opened within the wait time, and only once per car visit.

It opens as soon as the plate is read, before anything else is sent.

**The "Gate opened" message** goes where your notifications go: WhatsApp through WAHA
(`waha_url`, `waha_chat_ids`) first, `notify_entity` if that fails or WAHA isn't set up, and
nowhere if neither is set. It is a short text, `🚪 Gate opened` / `For My car (Dubai A 12345) ·
driveway 18:42`, sent each time the add-on opens the gate whatever `notify_for` says (with the
default `others` it is the only message about your own car). **Open gate now** in the panel
sends none. **Send test** in the Learning tab checks the same route.

The add-on doesn't know whether the gate is already open. With a press-style gate controller
(each press opens, stops or closes), a car arriving while the gate is open presses it again;
the wait time limits this to one press per arrival.

**My cars** shows the
gate, an **Open gate now** button, and **Last cars at the gate**: each of your cars and
whether the gate opened, or why not. The log has the same lines (`Gate opened`,
`Gate not opened`).

A plate can be copied, so use this for a driveway or garage gate, not as the only lock on a
house door. The `event.uae_lpr_plate` entity is still there for your own automations
(see `examples/automations.yaml`).

### Guest passes

A visitor (family, a cleaner, a plumber) can be let in for a while without making them one
of your cars. In **My cars → Guest passes**:

1. Type the plate as it is written, with the emirate if you know it (`SHJ K 31642`,
   `AUH 14 52731`; without the emirate, the emirate of a plate already seen with that code
   and number is used).
2. Give a name, and pick when it is valid: **From** (now by default) and **Until**, or the
   quick buttons *Tonight 11 PM*, *24 hours*, *3 days*, *1 week*.
3. Tick **🚪 Opens the gate** if the gate should open for it, and press **Add pass**.

While the pass is valid the plate is treated like a trusted plate: `known: true` with
`guest: true`, announced with the guest's name and `🎟 Guest pass, valid until …`, and the
gate opens if ticked (the same strict rules as for your cars: a real read, on the arriving
car, cameras and hours). Notifications count a guest as *others*, so with
`notify_for: others` you are told when your guest arrives. Before the pass starts and after
it ends, the plate is an ordinary plate again, and whatever the add-on knew about it before
is back. The list shows each pass as *starts later*, *valid now* or *ended*; ended passes are
removed after 30 days, or with **Remove** (tap it twice).

**✎ Edit** on a pass changes its plate (e.g. a typing mistake), name, a note, when it is valid
and whether it opens the gate. **+1 day** extends it by a day from its current end, and an
ended pass can be extended to use it again. The change applies at once: a corrected plate is
trusted instead of the old one.

## Storage and pictures

The add-on saves two pictures for each read, taken from Frigate: the plate and the car. They
are in the add-on's own storage (`/data/crops`, included in Home Assistant backups), next to
the database of reads. The **Learning** tab's **Storage and pictures** section shows how many
pictures there are and how much space they and the database use, and has two actions:

* **Clear saved pictures** (older than 7, 30 or 90 days, or all). The reads stay with their
  plate, times and details, and nothing learned is lost: emirate designs, misreads and your
  cars' look are kept as data, not pictures. By default it keeps the plate pictures of reads
  you verified (the **training dataset** download needs them) and the latest picture of each
  of your cars (shown in **My cars**); untick to delete those too.
* **Delete reads** (older than 7, 30 or 90 days, or all), with their pictures, from History
  and Visits. Reads the add-on learns from at each start are kept unless you tick the box:
  verified reads (emirate designs) and the newest exact reads of each of your cars (their
  look). Misreads and character confusions you taught are never deleted.

Both ask before deleting and can't be undone. To clear old pictures automatically, set
`picture_days` (e.g. `14`); it runs every 6 hours with the same defaults. Unverified reads
are already deleted after `keep_days`.

## Health watchdog

The add-on checks itself every minute and sends a message where your notifications go
(WhatsApp through WAHA, or `notify_entity`) when:

* **MQTT** has been disconnected for 5 minutes (no cars are read without it);
* **Frigate**'s API doesn't answer twice in a row (it is asked every 5 minutes);
* **no cars** came from Frigate for `watchdog_quiet_hours` (default 24): a camera, Frigate or
  its MQTT connection stopped;
* **errors** repeat: 5 or more within 10 minutes, with the last one in the message.

A problem is sent once, again every 6 hours while it lasts, and a **recovered** message when
it ends. The **Learning** tab's **Health** box shows each check now. With `watchdog: false`,
or with no notifications set up, nothing is sent and problems are only shown there and
logged (`Health: …`).

## Security

* **Guest passes are temporary.** A guest's plate is `known` only between the pass's start
  and end, and opens the gate only if that pass is ticked. Ended passes trust nothing.
* The live view only reaches the cameras set in `cameras`, and only their picture and
  stream: it can't be used to read anything else from Frigate.

* **`known: true` is strict.** It is set only when a frame read the registered plate
  exactly, when a misread you confirmed before reappears, or when the exact number was read
  and the code wasn't (common on Dubai plates). A near-miss such as `A 12346` for `A 12345`,
  or the same number with a different code, is reported as `seen_before` with
  `match: fuzzy` and **never** as `known`. Use `known` (or the `known_plate` event) for
  gates.
* **Your plate must be on the arriving car.** A read of your plate outside Frigate's box of
  the car being followed (your car parked beside it) is not `known`: it is kept for Review
  with `match: off-car`. A plate seen at the same spot during an earlier visit (last 24 hours,
  kept across restarts) is skipped for other cars.
* **A trained model is double-checked.** A model trained on your own cars can answer one of
  your plates for a picture without a readable plate. While it is in use, a read of one of
  your plates is read again by the built-in model, and is `known` only if that read contains
  the number too (one digit off allowed). Otherwise it is kept for Review with
  `match: unconfirmed`.
* The UI and API are reachable only through Home Assistant's ingress, which requires a
  logged-in user. Other add-ons on the internal network are refused, changes need a custom
  header (CSRF protection), and no port is opened on the host.
* Least privilege: no host network, no privileged mode, `/share` mounted read-only, and
  access to the Intel GPU only.
* Data from MQTT (camera names, event IDs) is escaped before it goes into URLs or MQTT
  topics. Images are limited to 40 megapixels.
* The emirate can't be verified from the plate image alone. A trusted plate is matched on
  code and number, so the same code and number from another emirate would also match.
* No LPR system should be the only lock on anything that matters: plates can be copied.
  Anyone who can publish to your MQTT broker can also fake these events, so keep Mosquitto
  password-protected (the default for the add-on).
