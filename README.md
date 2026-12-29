# UAE Plate Recognition: a Home Assistant add-on for Frigate

Self-learning licence plate recognition for **UAE plates**. It reads plates from your Frigate
cameras and returns the emirate, the category code and the number (`Dubai A 12345`,
`Abu Dhabi 14 52731`, `Sharjah 3 77120`). It learns from every read you confirm or correct.

* **Runs locally.** Uses the Intel iGPU through OpenVINO, or the CPU (about 40–110 ms per
  frame on x86). No cloud and no subscription. A Coral stays free for Frigate.
* **Understands the UAE plate grammar.** Letter codes, Abu Dhabi and Sharjah numeric codes,
  and 1–5 digit numbers. It also re-reads the white-on-red Abu Dhabi code box that generic
  models skip, and uses Frigate's own LPR text (0.16+, including 0.18's format) as extra
  evidence.
* **Learns your cameras.** It remembers misreads and character confusions, matches against
  plates it has seen before, and learns each emirate's plate appearance.
* **Knows each emirate's plate design.** Ajman's red writing and Abu Dhabi's red logo set the
  emirate from the first car. The others are learned from plates you confirm.
* **Safe for gates.** `known: true` is only set for plates you registered, and only when the
  plate was really read. It is never set on a near miss, and never when two of your plates
  share a number and the code wasn't read (`A 12345` / `B 12345` → "My car (A) or Car 2 (B)"),
  unless the car clearly looks like one of them. Your plate must also lie **on the car
  Frigate is following** (not your car parked beside it), plates parked in the same spot are
  skipped for other cars, and a trained model's read of your plate must be **confirmed by the
  built-in model** (a model trained on your cars can make up one of your plates for a picture
  without one). The built-in gate opening follows the same rules.
* **Home Assistant entities** (`sensor`, `image`, `event`) through MQTT discovery, and the
  result is written back to Frigate (sub label and recognised plate).
* **Review UI** in the HA sidebar (Ingress): confirm, fix, reject or delete reads, see every
  visit, manage your cars and plates, watch your cameras live, and watch accuracy improve.
* **My cars.** Your own cars with their latest picture, details and last visit, edited in one
  place.
* **Opens your gate.** Pick your gate from your Home Assistant entities, tick
  **🚪 Opens the gate** on a car, and the add-on opens it when it reads that plate: only your
  trusted cars, only on the cameras and hours you choose (12-hour times), with a message each
  time. No automation to write.
* **Guest passes.** Let a visitor's plate in for a while (tonight, 24 hours, a week, or your
  own dates): during the pass it is announced with the guest's name and, if you tick it,
  opens the gate. Before and after, it is an ordinary plate.
* **Health watchdog.** A message on WhatsApp or your notify entity when something stops
  working (MQTT or Frigate down, no cars for a day, repeated errors), and again when it
  recovers. The Learning tab shows the current health.
* **Car details and search.** Add the make, model, colour and notes to your plates. Every
  read's car colour is measured, and you can search and filter by plate, name, model,
  colour, notes and emirate.
* **Arrival, departure and visits.** When each car arrived and left, how long it stayed,
  and how often each plate comes, with `first_visit` for "new car" alerts.
* **Body type and your cars' look.** A small model, run once per car on the CPU, gives the
  body type (car, SUV, pickup, van...) and learns what your cars look like, so two of your
  cars with the same number can be told apart when the code isn't read.
* **Notifications** to WhatsApp **with the car's picture** (WAHA), the Home Assistant app or
  any notify entity: one message per car with the plate, name, make and model, and whether it
  was seen before; for every car, only cars that aren't yours, only yours, or only new plates.
* **Share a read on WhatsApp.** **📤 Share** on any read sends the car's details with its plate
  picture, enlarged: from your phone's share sheet, or straight through WAHA to your chats or
  any number.
* **Your storage, your choice.** See how much space pictures and reads use, clear saved
  pictures or delete old reads from the panel, or clear old pictures automatically.
* **Train your own UAE OCR model** in the Training tab: label camera photos, train on Google
  Colab (with your own pictures, public UAE datasets downloaded straight into Colab, or both),
  test and switch in the panel. The model also predicts the emirate.

## Supported plates

All seven emirates, in the long (one row) and short (two row) formats. The OCR reads the code
and number. The emirate comes from the code's shape (a number code is Abu Dhabi or Sharjah; a
two-letter code is Dubai) and from the plate's look:

| Emirate | Code | How the emirate is recognised |
|---|---|---|
| Dubai | 1–2 letters | Learned from confirmed reads; two-letter codes are always Dubai |
| Abu Dhabi | number 1–50 | **Red logo**, recognised from the start, even if the code isn't read |
| Sharjah | number 1–4 | Learned from confirmed reads |
| Ajman | letter | **Red "AJMAN" writing**, recognised from the start, even if the code isn't read |
| Umm Al Quwain | letter | Learned from confirmed reads (blue logo) |
| Ras Al Khaimah | letter | Learned from confirmed reads |
| Fujairah | letter | Learned from confirmed reads |

The panel draws each read in its emirate's design, with its logo: Dubai's DUBAI wordmark, Abu Dhabi's
red logo, Sharjah's name, Ajman's flag and red AJMAN, Umm Al Quwain's blue logo, Fujairah's
calligraphy, and Ras Al Khaimah's stacked calligraphy on a white plate.

![Plate designs](docs/images/emirates.png?v=0.7.2)

Your registered plates always keep the emirate you gave them. Night (infrared) pictures have no
colour, so the red marks only help in daylight. Set `default_emirate` for plates with no other
clue.

## Screenshots

The panel has eight tabs:

| Tab | What it's for |
|---|---|
| **Review** | Reads waiting for you: confirm, fix, reject or delete |
| **Live** | A camera live, with the last plate read on it |
| **History** | Every read, with search and filters |
| **Visits** | Every car that came, day by day, with arrival, departure and how long it stayed |
| **My cars** | Your own cars: picture, details, last visit; edit, add or remove; which open the gate |
| **Plates** | Every plate, yours (trusted) and learned |
| **Learning** | Accuracy, notifications (with **Send test**), what the add-on has learned, storage and clearing pictures |
| **Training** | Train your own UAE OCR model: add and label camera photos, download the training set, try a trained model and switch to it |
| **Test image** | Upload a picture to see what the add-on reads, without Frigate |

**Review.** Confirm, fix, reject or delete each read. Every answer teaches the recogniser. Each
read shows the car's model, colour and body type, and when it arrived and left (`Arrived 8:30 → left 9:18 (48 min)`).
**📤 Share** sends a read on WhatsApp: the car's details as text and its plate picture.

![Review tab](docs/images/review.png?v=0.7.2)

**Fixing a read.** Set the emirate, code and number, make it one of your cars (trusted), and
add the car's make and model, colour and notes, straight from Review or History.

![Fixing a read](docs/images/review_fix.png?v=0.7.2)

**Live.** Watch a camera live, with the last plate read on it underneath.

![Live tab](docs/images/live.png?v=0.7.2)

**Visits.** Every car that came, day by day: when it arrived, when it left and how long it stayed.
Tick *only my cars* for your own cars' comings and goings; click a row to open the read.

![Visits tab](docs/images/visits.png?v=0.7.2)

**My cars.** Your own (trusted) cars as cards: the latest picture of each, its name, make and
model, colour, body type and notes, its last visit, how often it came, and whether its look
is learned yet. **✎ Edit** changes the name and details in place; **＋ Add a car** registers a
new one; **Remove** stops trusting it. The gate box shows each car at the gate and whether it
opened, or why not, and has an **Open gate now** button. **🎟 Guest passes** lets a visitor's
plate in for a while (tonight, 24 hours, a week or your own dates), and opens the gate for it
if you tick it.

![My cars tab](docs/images/mycars.png?v=0.7.2)

**Gate settings** (in My cars). Pick the gate from your Home Assistant entities: covers,
switches, lights, buttons, locks or scripts, gates and garage doors first, with search. A
switch or light driving a relay can be turned off again after a moment, like a button press;
leave it on (*never*) when the device turns itself off, such as a KNX actuator with a pulse
function. Tick the cameras from the ones the add-on watches, choose the hours in 12-hour time,
and the rules. Then tick **🚪 Opens the gate** on the cars that may open it. With *Send me a
message each time the gate opens*, a short "🚪 Gate opened" text goes where your notifications
go (WhatsApp through WAHA, or your notify entity).

![Gate settings](docs/images/gate_settings.png?v=0.7.2)

**Search.** Find reads by plate, name, car model, colour, body type or notes, and filter by car
colour, body type and emirate (Review and History).

![Searching History](docs/images/search.png?v=0.7.2)

**Plates.** Trusted plates (yours, used for gates) and learned plates (used only to correct
spelling). **Seen** shows how often each plate came and when it was last seen. **✎ Edit** a
plate to set its name, make and model, colour and notes; they show on every read of that plate
and are sent to Home Assistant.

![Plates tab](docs/images/plates.png?v=0.7.2)

**Learning.** The **Health** of the add-on (MQTT, Frigate, cars arriving, errors), accuracy over time, where notifications go (with a **Send test** button), the inference device, **your cars by their look** (how many
pictures of each car the appearance model has learned, and which are recognised), the plate design and sample count of each
emirate, learned character confusions, and storage (clear saved
pictures, delete old reads).

![Learning tab](docs/images/learning.png?v=0.7.2)

**Storage and pictures** (in Learning). How many pictures are saved and how much space they
and the database use. Clear saved pictures (older than 7, 30, 90 days, or all) without losing
the reads or anything learned, or delete old reads. `picture_days` clears old pictures
automatically.

![Storage and pictures](docs/images/storage.png?v=0.7.2)

**Notifications.** One message per car on WhatsApp with the car's picture (through your WAHA
add-on), or as text to the Home Assistant app or any notify entity: the plate, camera and
arrival time, your name for the car, its make and model, colour and body type, and whether it
was seen before. Choose every car, only cars that aren't yours, only yours, or only new plates.
A read the add-on isn't sure of is sent too, marked *⚠️ Unsure read*, about 15 seconds after the
car arrives (also when it parks and stays). In the **Learning** tab,
**Last cars and what was sent** shows each car and why it was or wasn't sent.

![Notification](docs/images/notification.png?v=0.7.2)

**Training.** Train an OCR model on your own cameras: it learns your plates, the small Dubai
code letter and your camera angle. Its pictures are the reads you confirmed or corrected, full
reads of your registered plates, and camera photos you upload here: the add-on finds each
plate, you check and save it (or drag a box around a plate it missed). Then:

1. **Download the training set** (`uae_lpr_dataset.zip`).
2. **Open the training notebook in Google Colab** (free GPU), upload the zip and run all cells:
   about 1–2½ hours. It adds generated UAE plates, trains, and gives back `uae_ocr.onnx` and
   `uae_ocr_plate_config.yaml`. On your own PC, `tools/train_uae_ocr.py` does the same.
3. Upload both files in the tab. The add-on reads its test pictures (about one plate in seven,
   never trained on) with the current model and the new one and shows both scores. **Switch to the
   trained model** takes effect at once, with no restart; **Back to the built-in model** undoes it.

About 300 pictures make a good model; fewer still train, with more help from the generated plates.

<details>
<summary><b>Training on free Google Colab, step by step</b></summary>

Colab's free plan is enough: no payment card, only a Google account. It has daily GPU limits;
one training run fits easily. A computer is easiest.

**Before you start, collect pictures.** In **Training → Add camera photos**, add photos of cars
at your cameras (Frigate snapshots, Live tab screenshots, phone photos), check each plate and
press **Save**; drag a box around a plate it didn't find. **✓ Correct** and **Fix** in Review add
pictures too. 50+ pictures train a first model, about 300 a good one. Many different cars, night
pictures and plates showing the small code letter help most.

**Add a public UAE dataset (optional).** A Roboflow dataset that marks each plate's emirate,
code and number, such as [UAE Car Plates](https://universe.roboflow.com/uaeplates/uae-car-plates)
(about 600 plates, CC BY 4.0), adds hundreds of plates at once:

1. On the dataset's page press **Download Dataset → Download dataset → Continue**, choose the
   format **YOLOv8** (under TXT) and **Download zip to computer**. A free Roboflow account is needed.
2. In **Training → Add a public UAE dataset**, choose the zip. It is read on Home Assistant in a few
   minutes; live cars are read first.
3. Plates whose reads agree are added. The others are listed below it: correct the text and press
   **Save**, or **Skip**. **Remove the imported plates** takes them all out again.

The dataset only marks *where* the code and number are, so the add-on reads them: at several
widths (Roboflow stretched the photos to a square), and the code enlarged beside the number.
Brightness copies of the same photo are imported once, and a dataset imported twice is skipped.
Your own camera photos still matter most: they teach your cameras, angles and night light.

**On Colab:**

1. In **Training**, press **⬇ Download the training set** (`uae_lpr_dataset.zip`).
2. Press **Open the training notebook in Google Colab ↗** and sign in to Google.
3. **Runtime → Change runtime type → T4 GPU → Save.** Without the GPU, training takes hours.
4. **Runtime → Run all.** If Colab says the notebook isn't from Google, press **Run anyway**.
5. The install takes 2–4 minutes and prints **✅ GPU ready**. If it prints **⚠️ No GPU found**,
   do step 3 again and **Run all** again.
6. At **Choose Files**, pick `uae_lpr_dataset.zip`.
7. Training prints one line per pass, about 1–2½ hours in all, and stops early when the model
   stops improving (each pass about 90 s on the T4). Keep the tab open and click in it now and
   then: Colab disconnects idle tabs, and the trained model is lost with the session.
8. At the end the browser downloads `uae_ocr.onnx` and `uae_ocr_plate_config.yaml` (allow
   several downloads if asked). If nothing downloads: 📁 on the left → `uae_model` → ⋮ →
   **Download** for each file.

**Public datasets straight into Colab (no Home Assistant step):** the notebook comes with
"car plate" by zara hara (about 12,900 UAE plates, CC BY 4.0). A dataset that boxes every
character of a plate (classes `0`–`9`, `A`–`Z`) already holds each plate's text, so the notebook
uses it as it is. In the notebook's step 2, paste the dataset's Roboflow Universe link (ending in
`/dataset/<version>`) in `DATASETS`, and give your free Roboflow API key when asked (roboflow.com →
**Settings → API Keys**). It prints how many plates it took from each dataset. Keep
`USE_ADDON_SET = True` to add your add-on's training set too: your own cameras' plates, and the
plates the add-on keeps aside to test the model. Datasets that only box the whole plate or the
number (like *UAE Car Plates*) have no text and are skipped: import those in the Training tab.
On your PC: `python tools/train_uae_ocr.py uae_lpr_dataset.zip --chars car-plate.v26i.yolov8.zip`.

**Back in the add-on:**

1. In **Training**, step 3, choose **both files together** (Ctrl or Cmd).
2. Both models read the test plates kept out of training; the scores are shown side by side.
3. **Switch to the trained model** only if yours reads more plates exactly. **Back to the
   built-in model** undoes it at any time.

| Problem | Fix |
|---|---|
| "Usage limit reached", "Cannot connect to GPU backend", or the session shows only RAM and Disk (no GPU) | Colab's free GPU time is used up for now: try again later or the next day. Don't train on the CPU |
| Each line takes minutes | The GPU isn't on: step 3, then **Run all** |
| Colab disconnected before the files downloaded | Since the notebook's Drive step, a copy is in **My Drive → uae_lpr_models**. Without it, the model is lost: train again with **Run all** |
| `Train rows:` about 100,000 with a public dataset (each pass about 4 minutes) | An old copy of the training script: run the **1. Install the trainer** cell again, then **3. Train** |
| Your model scores lower than the current one | Add more pictures, especially of plates it gets wrong, and train again |
| An error in a cell | Send a screenshot of it in an issue |

Your pictures are deleted from Colab when the session ends (**Runtime → Disconnect and delete
runtime** ends it now). Prefer your own PC? `pip install "fast-plate-ocr[train,onnx]==1.1.0"`, then
`python tools/train_uae_ocr.py uae_lpr_dataset.zip --out uae_model`.

</details>

![Training tab](docs/images/training.png?v=0.7.2)

**Test image.** Upload a car picture to see what the add-on finds, without Frigate: the plate, the
car's colour and body type, which of your cars it looks like, and its make and model. Nothing is saved.

![Test image tab](docs/images/test_image.png?v=0.7.2)

<sub>Screenshots and plate drawings use made-up plate numbers; the car photo is a sample image with its
plate replaced and the cars around it blurred. The logos are simplified drawings,
not the official emblems. The Fujairah and Ras Al Khaimah calligraphy uses the [Aref Ruqaa](https://github.com/alif-type/aref-ruqaa)
font (SIL Open Font License 1.1, see `uae_lpr/app/static/fonts/ArefRuqaa-OFL.txt`). Body type and
appearance use MobileNetV2 from the [ONNX Model Zoo](https://github.com/onnx/models) (Apache-2.0),
downloaded when the add-on is built.</sub>

## Install

Use the **official Add-on Store** (not HACS: HACS is for integrations, not add-ons).

1. In Home Assistant, go to **Settings → Add-ons → Add-on Store → ⋮ → Repositories** and add
   `https://github.com/ghaithalsiri/uae-lpr-addon`.
2. Install **UAE Plate Recognition**. The first build takes 5–15 minutes because the models
   are baked into the image.
3. Open the add-on's **Configuration** tab (not `configuration.yaml`) and set at least:

   ```yaml
   frigate_url: http://ccab4aaf-frigate:5000   # Frigate (Full Access): http://ccab4aaf-frigate-fa:5000
   cameras:
     - front_gate      # Frigate camera names; any case, "camera.front_gate" also works
   default_emirate: DXB
   ```

4. Start the add-on and open the **Log**. A healthy start looks like this:

   ```
   UAE Plate Recognition 0.7.2
   Loaded 2 known plates, 0 learned aliases, 0 emirate samples
   Running models on: openvino-cpu+gpu
   Body type and car appearance: on (CPU, once per car)
   Notifications: WhatsApp (WAHA) with picture to 1 chat, for every car except yours
   Gate: cover.garage_gate opens for 2 of your cars, cameras driveway, 05:00-23:30
   Frigate reachable at http://ccab4aaf-frigate:5000. Frigate cameras: backyard, front_gate
   front_gate: OK, receiving pictures (1920x1080)
   ```

5. Register your own cars in the **Plates** tab (or under `known_plates` in the options).
6. Optional, notifications: add your WhatsApp (WAHA) add-on or a notify entity, then press
   **Send test** in the **Learning** tab:

   ```yaml
   waha_url: http://xxxxxxxx-waha:3000      # your WAHA add-on (with the car's picture)
   waha_api_key: YOUR_WAHA_API_KEY
   waha_chat_ids:
     - "971501234567@c.us"
   notify_entity: notify.mobile_app_phone   # or text only, to any notify entity
   notify_for: others                       # all, others, mine or new
   ```
7. Optional, open a gate for your cars: in **My cars**, press **Set up the gate**, pick the
   gate from your Home Assistant entities, tick its camera and choose the hours, then tick
   **🚪 Opens the gate** on your cars.

Requirements: Frigate with MQTT enabled, and the Mosquitto broker add-on (detected
automatically).

**Other ways to run it:** copy the `uae_lpr` folder to `/addons/` for a local add-on, or use
`docker-compose.yml` for Home Assistant Container (no Supervisor). Without the Supervisor there
is no Home Assistant API access, so the built-in gate opening and notifications through a
notify entity don't work there (WAHA notifications and the MQTT entities do); use automations
on `event.uae_lpr_plate` instead.

## Hardware

On an Intel mini PC with Quick Sync and a Coral, the work is split:

| Hardware | Used by | For |
|---|---|---|
| Google Coral | Frigate | Object detection |
| Intel iGPU, video decode (Quick Sync) | Frigate | Decoding camera streams |
| Intel iGPU, compute (OpenVINO) | this add-on | Plate OCR (and detection where the driver allows) |

`inference_device: auto` tries the GPU, then the GPU in FP32, then the detector on the CPU
with OCR on the GPU (`openvino-cpu+gpu`), then the CPU only. It remembers what worked, so
later starts skip the failed attempts.

## How it works

The add-on never scans the video itself. **Frigate** watches the cameras; the add-on reads
plates only when Frigate reports a car (or another chosen `labels` object).

**1. The trigger.** Frigate sees a car and sends an MQTT event with its box in the picture.
The add-on starts a *visit* for that car (log: `… car detected, reading plates`) and takes
a picture from Frigate. Frigate keeps sending updates while the car moves; with
`use_frigate_lpr_text`, Frigate's own plate text counts as one more read. Frigate's
**end** event closes the visit.

**2. Each picture.**

1. **Crop:** only Frigate's box around the car is read (or its plate box, if it found one).
2. **Find the plate:** the plate detector boxes every plate in that area.
3. **Read:** the OCR model reads the plate crop (your trained model, once switched on in the
   Training tab, also predicts the emirate).
4. **UAE fixes:** the small Dubai code letter is read again enlarged beside the number;
   an Abu Dhabi code in its red box is read on its own; tilted plates are straightened;
   a code and number read as one are split.
5. **Plate rules:** the text is checked against UAE formats (which emirate issues which
   codes); the emirate comes from the code, the plate's design (Abu Dhabi's red logo,
   Ajman's red word), the learned emirate looks and the trained model.
6. **Your cars:** the read is matched against your registered plates and against misreads
   you corrected in Review.
7. **Checks before it counts as your car:**
   * **Parked cars:** a plate another visit saw at the same spot (last 24 hours, kept across
     restarts) that isn't on this car is a parked car's, and is skipped.
   * **On the car:** your plate must lie inside Frigate's box of the car being followed.
   * **Second opinion:** with a trained model in use, the built-in model reads the same plate
     picture, and must read your car's number too (one digit off allowed). Other plates
     aren't read twice.

   A read that fails a check is kept for Review, never announced as your car, and nothing is
   learned from it.

**3. Several pictures per car.** Until the plate is decided, the add-on takes a new picture
every `min_frame_interval` (0.7 s) for up to `follow_car_seconds` (10 s), not only on
Frigate's updates; at most `max_frames_per_event` (8) per visit, and about 3 for a parked
car. Every read is a vote; reads that agree make the plate more certain.

**4. Deciding.** The plate is published as soon as **one** of these holds:

* one of **your registered cars** is read in full (exactly, or a misread you confirmed before);
* only the number was read, two of your cars share it, and the **car's look** tells them apart;
* **three pictures agree** on the same plate;

**and** one read was clear enough (`clear_read_confidence`, 0.7), so a far, blurry read isn't
decided on. Publishing runs in this order: the **gate** opens first (your car, switched on for
the gate), then the **notification** with the car picture, then the **MQTT / Home Assistant**
sensors. A read that never becomes sure is sent as *⚠️ Unsure read* after
`follow_car_seconds` + 5 seconds (15 s), and stored for **Review** when the visit ends. A
visit that goes quiet (a parked car) is closed after 3 minutes.

**5. Afterwards.** The car's colour and body type are worked out in the background (they
never slow the gate down); the read is stored in Review with its pictures; the add-on learns
the emirate's look and your car's look, and your corrections teach it misreads.

**A typical arrival of your car:**

| Time | What happens |
|---|---|
| 0.0 s | Frigate: car on the Driveway camera; first picture |
| 0.3 s | Read `A12345` at 49%: the car is still far away, so the add-on waits |
| 0.7–2 s | More pictures as the car comes closer |
| ~1.5 s | Read `A12345` at 90%: clear, and it is your car: **gate opens**, notification sent |
| later | Colour and body type added; the visit ends when the car leaves or parks |

The log shows each step: `… car detected, reading plates`, `… read but not clearly (49%):
waiting for a clearer picture`, then the decision ending in `… 1.5 s after the car was seen`.

## Every read and what it means

| Log / UI | Meaning |
|---|---|
| `… match=exact, 0.9 s after the car was seen` | How long the read took from Frigate first seeing the car. Most of it is Frigate tracking the car and the plate getting big enough to read; the add-on's own work is about 0.1 s a frame |
| `match=exact` | The registered plate was read exactly: `known: true` |
| `match=alias` | A misread you corrected before was seen again: `known: true` |
| `match=number` | The exact number was read without the code, and only one registered plate has it: `known: true` |
| `match=fuzzy` | A near miss of a registered plate: `seen_before: true`, never `known` |
| `match=appearance` | Two of your plates share the number, the code wasn't read, and the car clearly looks like one of them: `known: true` |
| `name: "My car (A) or Car 2 (B)"` | Two registered plates share the number, the code wasn't read, and the look didn't decide: never `known` |
| `ended: no plate found` | Frigate saw a vehicle but no plate could be read |
| `Gate opened` / `Gate not opened (reason)` | What the gate did for one of your cars: e.g. `this car isn't switched on for the gate`, `outside the gate hours`, `the gate was opened 20 s ago (cooldown)` |
| `Notification sent` / `Notification skipped (reason)` | What happened to that car's notification: e.g. `your car; notify_for is others`, `same plate … (notify_cooldown)` |
| **plate not on this car** (Review) / `… was read, but not on the car Frigate is following` | Your plate was read outside the arriving car's box, most likely your car parked beside it: no gate, no name |
| **not confirmed** (Review) / `… read by the trained model, but the built-in model reads '' in the same picture` | Your trained model read one of your plates, the built-in model didn't read that number: possibly made up. No gate, no name |
| `… is a parked car's plate (same spot as before), not this car's: skipped` | A plate seen at the same spot during an earlier visit, not on this car |
| `Not learned as a misread of …: … is another car you know` | You fixed a read whose text is exactly another of your plates: that car was in the picture, it isn't a misread |

See [`uae_lpr/DOCS.md`](uae_lpr/DOCS.md) for all options, entities, camera tips and the
security model, and [`examples/automations.yaml`](examples/automations.yaml) for a
gate-opening automation.

## Troubleshooting

| Problem | Fix |
|---|---|
| Build fails with `apt-get: not found` | Update to 0.2.3 or later |
| `Camera 'x' is not a Frigate camera` | Use one of the names the log lists |
| `Cannot reach Frigate` | Check `frigate_url` (Full Access Frigate ends in `-fa:5000`) |
| The panel looks outdated after an update, or Save says "page is out of date" | HA app: **Settings → Companion app → Troubleshooting → Reset frontend cache**, then reopen the app |
| Send test works but a car isn't notified | **Learning → Last cars and what was sent** says why. Your own cars are skipped with `notify_for: others` (use `all`); the same plate isn't sent again within `notify_cooldown` |
| The gate didn't open for my car | **My cars → Last cars at the gate** says why: the car isn't ticked **🚪 Opens the gate**, another camera, outside the hours, *full plate only* with only the number read, or Home Assistant's error. A car that isn't listed wasn't read as your car (check Review) |
| The gate opens and then stops or closes again | A press-style relay got two presses: if the device turns itself off (e.g. a KNX pulse actuator), set **Then turn it off again after** to *never* |
| No "Gate opened" message | It goes where notifications go: press **Send test** in Learning. With neither WAHA nor `notify_entity` set, none is sent |
| The gate entity isn't in the list | **Gate settings** lists covers, switches, lights, buttons, locks, scripts and input booleans. For anything else (e.g. a relay needing several steps), make a script that opens it and pick the script |
| **Open gate now** fails | The error is shown under the gate: check the entity works from Home Assistant itself (Developer tools → Actions) |
| Send test fails | The Learning tab shows the error: check `waha_url` (the WAHA add-on's hostname, port 3000), `waha_api_key`, `waha_session` and that the WAHA session is connected |
| Cars are read later than before | Look at `… s after the car was seen` in the log. Since 0.5.6 the add-on keeps taking pictures of a new car until its plate is read (`follow_car_seconds`), instead of waiting for Frigate's next update. If it is still slow: lower `min_frame_interval` (e.g. 0.4), keep the **Live** tab closed when you don't need it, and check Frigate's own CPU use |
| A far, blurry read decides (gate, message), or your car is decided on later than you'd like | Since 0.6.7 a car's plate is only decided on once one read is at least `clear_read_confidence` sure (default 0.7); the log says `… read but not clearly (49%): waiting for a clearer picture`. Raise it to wait for sharper pictures, lower it (or `0`) to decide sooner. A plate that never gets clearer is still decided on after about 15 seconds |
| The gate opened for a car that isn't yours | Update to 0.6.10 or later: your plate must be on the arriving car (0.6.9) and a trained model's read must be confirmed by the built-in model (0.6.10). Delete that read in Review (don't press Correct or Fix) |
| Your own car is marked **not confirmed** | The built-in model couldn't read the number in that picture (far, blurry, at night). The gate waits for a picture where both agree; send the log lines in an issue if it keeps happening |
| `Bad message on frigate/events … 'list' object has no attribute 'upper'` | Frigate 0.17+ sends its plate text in a new format: update to 0.6.11. Before that, those cars weren't read |
| A guest pass doesn't open the gate | The pass must be **valid now** (My cars → Guest passes), ticked **🚪 Opens the gate**, and the gate's own rules (cameras, hours, *full plate only*) apply. Write the plate as it is read, with the emirate if you know it (`SHJ K 31642`) |
| Health: **No cars from Frigate** | No car events reached the add-on for `watchdog_quiet_hours`. Check the camera in Frigate, Frigate's MQTT settings, and the add-on's `cameras` and `labels` options. Raise `watchdog_quiet_hours` if your driveway is often quiet that long (e.g. a holiday), or set it to `0` |
| Too many health messages | Set `watchdog` to `false`: problems are then only shown in the Learning tab and the log |
| Motorcycles (delivery bikes) are read | Remove `motorcycle` from the add-on's `labels` option. To stop Frigate tracking them too, remove it from the camera's `objects: track:` |
| Many reads miss the code letter | Train your own model in the **Training** tab. Since 0.5.8 the small code letter of Dubai-style plates is read in a second pass (the plate is straightened and the letter enlarged next to the number). If it is still missed: make the plate bigger in the image (zoom, a dedicated camera or a higher detect resolution in Frigate) and use a faster shutter at night. Press **✓ Correct** or **Fix** on reads in Review: a corrected misread is remembered |

## Layout

```
uae_lpr/                 the add-on
  config.yaml            add-on manifest and options schema
  Dockerfile             python:3.12-slim + models baked in
  app/
    uae_plates.py        UAE plate grammar, OCR-to-candidates
    learning.py          confusion model, misread memory, known-plate matching, voting
    appearance.py        body type and car appearance (MobileNetV2, once per car)
    emirate.py           emirate from the plate design (red marks) and a learned kNN on colour and layout
    recognizer.py        plate detector + OCR (fast-alpr), device selection, Abu Dhabi code box
    platefix.py          straightening plates, reading the small Dubai code letter
    training.py          Training tab: labelled photos, the training set, testing and switching models
    roboflow.py          importing a public Roboflow dataset (YOLO boxes of the emirate, code and number)
    processor.py         per-event pipeline, trust rules, publishing, learning from reviews
    notify.py            notifications: WhatsApp with picture (WAHA) or any HA notify entity
    gate.py              opens your gate for the cars you choose
    bridge.py            Frigate MQTT/HTTP in, HA MQTT discovery out, startup checks
    storage.py           SQLite + crops in /data
    web.py, static/      review UI and API (ingress only)
tools/train_uae_ocr.py   train a UAE OCR model from the training set (on a PC)
notebooks/train_uae_ocr.ipynb  the same on Google Colab (free GPU)
tests/                   pytest suite
```

## Development

```bash
pip install -r requirements-dev.txt
pytest
```

See [`uae_lpr/CHANGELOG.md`](uae_lpr/CHANGELOG.md) for the release history.
