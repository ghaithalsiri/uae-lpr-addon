# Changelog

## 0.7.4
- **Fix: a guest with a valid pass was not let in after you corrected one of their reads.**
  Pressing **✓ Correct** or **Fix** on a read of the guest's plate saved it as an ordinary
  learned plate, which replaced the guest in the add-on's memory. The guest's next visit was
  then read as that plate (`alias match`, with the name, but not trusted): no guest line in
  the message, no gate, no "Gate opened". The pass is now looked up by the plate itself on
  every read, and correcting a guest's read keeps the guest until the pass ends (the plate
  then becomes the learned plate, with the name you gave).
- With your own trained model, a guest's read is still double-checked by the built-in model,
  whichever entry it matched.
- A guest pass ending in another year shows the year (`Wed, 29 Dec 2027`): a pass made for
  a year by mistake is visible.

## 0.7.3
- **Edit a guest pass.** **✎ Edit** on each pass in **My cars → Guest passes** changes the
  plate, name, a note, from/until and whether it opens the gate, with quick buttons (**+1 day**
  extends the pass from its current end, *Tonight 11 PM*, *24 hours*, *1 week*). An ended
  pass can be extended to use it again. A corrected plate is trusted at once, the old one no
  longer.
- **Remove** on a guest pass now asks with a second tap instead of a pop-up, which doesn't
  always show in the Home Assistant app.

## 0.7.2
- **The panel fits phones.** Every tab was checked at phone width (360 and 390 px):
  - **Guest passes** are shown as cards (plate, name, status and times) instead of a wide
    table that pushed the page sideways; the form fills the width.
  - **Visits** and **Plates** show each row as a small card on a phone instead of a table to
    scroll sideways.
  - **Gate settings** fit the screen (one column on a phone, times kept on one line).
  - **Learning**: the stat tiles sit two side by side and both emirate plate designs fit.
  - Inputs use 16 px text on phones, so an iPhone no longer zooms in when you tap one; card
    grids can't get wider than the screen on small phones.
  - In dark mode, links and the green/red chips (*valid now*, *problem*) are easier to read.

## 0.7.1
- **Share a read on WhatsApp.** A **📤 Share** button on each read (Review and History)
  prepares a message with the car's details (plate, name, make and model, colour, body
  type, notes, camera and time, visits, how sure the read is) and its plate picture,
  enlarged with the plate written under it. Edit the text, then send it from your phone's
  share sheet (picture and text), straight through WAHA to your chats or to any number you
  type, or copy the text, download the picture, or open WhatsApp with the text only.

## 0.7.0
- **Guest passes.** In **My cars → Guest passes**, let a visitor's plate in for a while:
  type the plate and a name, pick until when (*Tonight 11 PM*, *24 hours*, *3 days*, *1 week*
  or your own dates and times) and whether it opens the gate. While the pass is valid the
  plate is trusted like your cars (`known: true`, plus `guest: true` and `guest_until`),
  announced with the guest's name and "🎟 Guest pass, valid until …", and opens the gate if
  ticked, with the same strict checks as your cars (a real read, on the arriving car,
  confirmed, gate cameras and hours). Notifications count guests as *others*. Before and
  after the pass the plate is an ordinary plate again. Ended passes are removed after 30 days.
- **Health watchdog.** The add-on checks itself every minute and sends a message where your
  notifications go when MQTT is disconnected for 5 minutes, Frigate's API doesn't answer,
  no cars came from Frigate for `watchdog_quiet_hours` (default 24), or errors repeat (5 in
  10 minutes); again every 6 hours while it lasts, and "recovered" when it ends. The
  **Learning** tab shows a **Health** box. New options: `watchdog` (default on) and
  `watchdog_quiet_hours` (`0` turns that check off).

## 0.6.11
- **Fix: Frigate 0.17+/0.18 plate text stopped cars being read.** Frigate now sends its own
  plate read (`recognized_license_plate`) as a `[text, score]` list; the add-on expected plain
  text, logged `Bad message on frigate/events ... 'list' object has no attribute 'upper'` and
  dropped the whole update, so the car was not followed. Both formats are read now, and a
  problem with Frigate's text can no longer stop the car being read.

## 0.6.10
- **Security: a trained model's read of your plate must be confirmed by the built-in model.**
  A trained model learns your own cars best, and it can answer one of your plates for a
  picture with no readable plate in it: a car's grille was read as one of your plates, 99%
  sure, and the gate opened for another car. Now, while a trained model reads the plates, a
  read of one of your plates also goes to the built-in model (the same plate picture, one
  extra read): it counts as your car (gate, name) only if the built-in model reads its number
  too (one digit off allowed; it often misses the code letter, which is fine). Otherwise it is
  kept for review as an unsure read, marked **not confirmed**, and nothing is learned from it.
  Logged as `... read by the trained model, but the built-in model reads '' in the same
  picture: not confirmed`. Other plates are not read twice.

## 0.6.9
- **Security: your plate must be on the arriving car.** Another car arrived while one of your
  cars was parked in view; your parked car's plate was read, and the arriving car was taken
  for yours: the gate opened. Now a read of your plate that lies outside Frigate's box of the
  car being followed is not your car: no gate, no "arrived" with your name. It is kept for
  review as an unsure read, marked **plate not on this car**, and nothing is learned from it.
  Logged as `... was read, but not on the car Frigate is following (a parked car's plate?)`.
- **Parked spots are kept across restarts.** Where plates were seen parked was forgotten at
  every restart (an update included), so the next car could be read as the parked one.

## 0.6.8
- **A fix no longer turns one of your cars into another.** When a car arrived and the plate of
  your other car (parked in the picture) was read, fixing the read taught "that plate means
  this car", so every later read of your parked car was shown as the arriving one. Now a fix
  whose read is exactly the plate of another car you know is not learned as a misread, an
  exact read of a car you know always beats a learned misread, and such lessons saved by
  older versions are forgotten at start (with the character mix-ups they added).
- **A fix that changes most of the plate teaches no character mix-ups.** It is another car's
  plate, not a misread (more than 2 characters changed); the exact read is still remembered.
- **A parked car's plate is skipped for other cars.** A plate another car's visit saw at the
  same spot in the picture (in the last 24 hours), and that isn't on the arriving car's own
  Frigate box, is a parked car's: it is no longer read for the arriving car. The parked car is
  still read when it leaves, its plate being on its own box. Logged as
  `... is a parked car's plate (same spot as before), not this car's: skipped`.

## 0.6.7
- **New option `clear_read_confidence` (default 0.7): wait for a clear read.** A car's plate
  read far away and blurry (e.g. your car at 49%) was decided on at once, gate and message
  included. Now, while the car is still arriving, its plate is published only once one read is
  at least this sure; the add-on keeps taking pictures as the car comes closer. A plate that
  never gets clearer (a car that stops far away) is still decided on after
  `follow_car_seconds` + 5 seconds or when it leaves. `0` decides on the first read as before.

## 0.6.6
- **The number code in a red box (Abu Dhabi) is checked on its own.** A trained model read the
  white code on red as another number (21 as 17), and the built-in model often runs it into
  the number.
  The box is now read separately: its digits made dark on light and put beside the plate's big
  digits only (the emirate name between them confused the OCR). Its code is used when it is
  confident and the number matches the first read (or is one digit off it). Only red or orange
  boxes count, so Dubai's coloured logo or a red car beside the plate is never read as a code;
  a box cut in two by the plate detector is joined.

## 0.6.5
- **Training photos: the emirate guess follows the plate's code and your trained model.** A
  number code like 4 (Abu Dhabi or Sharjah) was guessed as your usual emirate even when that
  emirate never issues number codes (an Abu Dhabi plate came up as Dubai). Now the emirate your
  trained UAE model sees is used when it is sure, then your usual emirate only if it issues
  that kind of code, then the likeliest emirate that does. Live camera reads already did this.

## 0.6.4
- **Fix: "internal error" when pressing Switch to the trained model.** The model was copied to
  `/share/uae_lpr/models`, but the add-on mounts `/share` read-only. It is now kept with the
  add-on's own data (`/data/models`, part of add-on backups).
- A trained model you uploaded and tested stays ready after a restart or update: press
  **Switch to the trained model** without uploading it again.
- The Training tab gives Colab's real training time: about 1–2½ hours on the free GPU.

## 0.6.3
- **Fix: a large dataset zip failed with "Content Too Large".** Home Assistant's ingress refuses
  big uploads, so the Training tab now sends the zip in pieces under 1 MB (retrying a piece that
  fails) and the add-on joins them before importing.

## 0.6.2
- **Training: add a public UAE dataset.** Choose a Roboflow dataset exported as a YOLOv8 zip
  (e.g. UAE Car Plates, about 600 plates, CC BY 4.0) in the Training tab. Its boxes mark the
  emirate, the code and the number, not the text, so the add-on reads each plate. Roboflow
  stretched the photos to a square, so each plate is read at several widths and in three ways:
  the number alone, the whole plate, and the code enlarged beside the number. Plates where most
  reads agree are added; the others are listed to check and save, or skip.
  - Brightness copies of one photo are imported once, and a second import of the same
    dataset skips what it already has. **Remove the imported plates** takes them out.
  - Live cars come first: the import waits while a car is being read.
  - The training set download names the dataset's source in `ATTRIBUTION.txt`.

## 0.6.1
- **Unsure reads are sent about 15 seconds after the car arrives, not 3 minutes later.**
  An unsure read (e.g. only the number was read and two of your cars share it) was sent
  when the car's visit ended; a car that parks never ends its event, so it waited for the
  180-second timeout. It now goes out `follow_car_seconds` + 5 seconds after the car was
  seen, and the event stays open so a later picture can still publish the plate.
- **"First time seen" is no longer shown** for a number that could be one of your cars:
  the visits of all the plates it could be are counted.

## 0.6.0
- **Training tab: train your own UAE OCR model.**
  - **Add camera photos:** upload photos from your cameras or phone; the add-on finds each plate
    and what it reads, you check and save it, or drag a box around a plate it missed.
  - **Training set:** your uploads, the reads you confirmed or corrected, and the newest full
    reads of your registered plates, with progress towards a good size. About one plate in
    seven is kept aside to test a trained model.
  - **Google Colab notebook** (`notebooks/train_uae_ocr.ipynb`): upload the training set, run all
    cells on a free GPU, download the model. `tools/train_uae_ocr.py` does the same on a PC.
  - **Try a trained model:** upload `uae_ocr.onnx` and its `.yaml`; the current and the new model
    read the test pictures and both scores are shown. **Switch to the trained model** takes effect
    at once with no restart, and **Back to the built-in model** undoes it.
- The training set download now includes uploaded photos and full reads of your registered
  plates, and marks the test pictures.

## 0.5.8
- **The small code letter on Dubai-style plates is read:** the generic OCR reads the big
  number and skips the small letter under DUBAI, more so on a tilted plate. When only a
  number is read, the plate is now straightened, the letter is found left of the number,
  enlarged and read again beside it. The letter is used only when the re-reads agree, are
  confident, and read the same number. On test plates with a small code: 16 of 24 read in
  full, up from 2 of 24. Costs about 50 ms, only on pictures where just a number was read.
- **Tilted plates:** a number too long for a UAE plate (repeated digits, e.g. 7 digits for 5)
  is read again from the straightened plate.

## 0.5.7
- **Your cars told apart by their look are published at once:** when only the number is
  read and two of your cars share it, a read decided by the car's look used to wait for three
  pictures or for the car to leave. It is now published on the first picture, so the gate
  opens and Home Assistant hears about it seconds sooner.
- For such reads the car's look is worked out before the read is published (other reads
  still publish first and add the look a moment later).

## 0.5.6
- **Cars are read much sooner:** until a new car's plate is read, the add-on takes a picture
  from Frigate every `min_frame_interval` instead of waiting for Frigate's next MQTT update.
  Frigate sends few updates while a car rolls slowly up a driveway, so the plate could be
  read seconds late (in a test: 9.5 s before, 2.5 s now). New option `follow_car_seconds`
  (default 10; 0 = the old behaviour). Parked cars are not followed.

## 0.5.5
- **Faster to the gate and Home Assistant:** the car's body type and look are worked out
  after the plate is published instead of before it, so the first read of a car isn't held
  up by the vehicle model (it fills in the body type a moment later).
- **WhatsApp message for your own cars at once:** a full read of one of your cars (exact or
  a learned misread) is sent without the settle wait; other reads wait 2.5 s (was 4 s) in
  case the read is revised while the car is still moving.
- **Background jobs give way:** measuring colours and looks of older reads after a restart
  pauses while a car is being read.
- The log shows how long each read took: `… s after the car was seen`.

## 0.5.4
- **Lights as gates:** a light (e.g. a relay exposed as `light.gate_open`) can be the gate;
  it is turned on to open.
- **Turn it off again after…** (Gate settings): for a switch, light or input boolean that
  drives a relay like a push button, the add-on turns it off again after ½ to 10 seconds.

## 0.5.3
- **Gate settings in the panel** (My cars → **Set up the gate** / **⚙ Gate settings**):
  pick the gate from your Home Assistant entities by name (gates and garage doors first,
  with search), tick the cameras from the ones the add-on watches, and choose the hours with
  12-hour time pickers. The settings are kept in the add-on's data.
- The `gate_*` add-on options are gone; values set in 0.5.2 are carried over once.

## 0.5.2
- **Opens your gate.** Set `gate_entity` (a cover, switch, button, lock, script or
  input_boolean) and tick **🚪 Opens the gate** on your cars in **My cars**: the add-on opens it
  as soon as one of them is read. Only trusted cars that were really read; `gate_cameras`,
  `gate_hours`, `gate_strict` (full plate only) and `gate_cooldown` limit it further, and
  `gate_notify` sends a message each time. My cars shows the gate, **Open gate now**, and the
  last cars at the gate with the reason when it didn't open.
- Each read now carries `known_key`: which of your plates it is, even when only the number
  was read.

## 0.5.1
- **Storage and pictures** (Learning tab): how many plate and car pictures are saved and the
  space they and the database use. **Clear saved pictures** older than 7, 30, 90 days or all,
  keeping the reads and everything learned (by default it keeps the plate pictures of verified
  reads, which the training dataset needs, and the latest picture of each of your cars).
  **Delete reads** older than 7, 30, 90 days or all, keeping the reads the add-on learns from
  unless asked.
- New option `picture_days`: clear pictures older than this automatically.
- Fix: the `keep_days` clean-up no longer deletes the newest exact reads of your cars, so the
  look of your cars isn't forgotten after a restart.

## 0.5.0
- **My cars tab:** each of your trusted cars as a card with its latest picture, plate, name,
  make and model, colour, body type, notes, last visit and number of visits, and whether its
  look is learned. Edit the details in place, add a car, or remove one.

## 0.4.9
- **Why wasn't a car notified?** The Learning tab lists the last cars and what happened to
  each (sent, skipped and why, or failed with the error), and the log says the same. Your own
  cars aren't sent with `notify_for: others` (the default): use `all` to get them too.
- Low-confidence reads, which go only to Review, are now notified too, marked
  *⚠️ Unsure read*. So are unknown plates when `publish_unknown_plates` is off.

## 0.4.8
- README: new screenshots of every tab, a notification example, and notification setup in
  the install steps.
- The log says which cars are notified in plain words.

## 0.4.7
- **WhatsApp with the car's picture:** set `waha_url`, `waha_api_key` and `waha_chat_ids`
  (phone numbers, `…@c.us` or groups `…@g.us`) and each notification is sent through WAHA
  with the car's picture and the details as the caption. With `notify_entity` set too, the
  text goes there if the picture can't be sent. **Send test** sends the last car's picture.

## 0.4.6
- **Notifications:** set `notify_entity` (for example a WhatsApp notify entity such as
  `notify.waha_me`, or `notify.mobile_app_phone`) and get one message per car: plate, name,
  camera and arrival time, make, model, colour and body, notes, *your car* or *looks like*,
  and first time seen or how often it came before. `notify_for` chooses every car, cars
  that aren't yours (default), only yours, or only new plates; `notify_cooldown` stops
  repeats for the same plate. A read made while the car is still moving waits a few seconds
  so a corrected misread isn't sent. The **Learning** tab shows the status and has a
  **Send test** button. The add-on now uses the Home Assistant API (`homeassistant_api`).

## 0.4.5
- **Test image shows the car:** colour, body type, which of your cars it looks like (with
  the similarity to each of them), and the make and model, from the plate's details or,
  when no plate is read, from the car it looks like. Each plate found also shows its
  saved make, model, colour and notes. Nothing is saved or learned from a test.

## 0.4.4
- **Visits tab:** every car that came, day by day, with arrival, departure and how long it
  stayed; *only my cars* filter; click a row to open the read. The **Seen** column in
  Plates opens that plate's visits.
- **Your cars by their look** in the Learning tab: pictures learned per car and which are
  recognised.
- Reads show **recognised by look** when the look decided between two of your cars, and
  *looks like …* when a car looks like one of yours. Arrival and departure are now spelled
  out (`Arrived … → left … (48 min)`).

## 0.4.3
- **Set the body type yourself:** the Fix form and the plate **✎ Edit** have a body type
  choice. What you set wins over the detected type (which can be wrong, e.g. an SUV seen
  as a van), in the cards, the type filter and Home Assistant's `body_type`.
- The panel uses more of wide screens (up to 1800 px, more cards per row).

## 0.4.2
- Fixed: typing in the search box and switching tab straight away showed a script error.
- Fixed: the Live tab could miss the last plate when the camera name differed in case.
- README: new screenshots with arrival and departure, body type, the Seen column and the
  body type and appearance status.

## 0.4.1
- Reads saved before 0.4.0 get their body type and look measured from their saved car
  pictures once, slowly, in the background, so your cars are recognised by their look
  straight away instead of after new reads.

## 0.4.0
- **Arrival and departure:** each read keeps when the car arrived and left (the start and
  end of its Frigate event), shown in Review and History with how long it stayed.
- **Visits:** the Plates tab shows how often each plate was seen and when it was last
  seen. Home Assistant gets `arrived`, `visits_before`, `last_visit` and `first_visit`.
- **Body type:** car, SUV, pickup, van, bus, truck or motorcycle, from a small model
  (MobileNetV2) run once per car on the CPU (about 10–20 ms). New filter and `body_type`
  attribute.
- **Your cars by their look:** the add-on learns what each of your cars looks like. When
  two of your plates share a number and only the number is read, it picks the car it
  clearly looks like (`match: appearance`). Home Assistant also gets `looks_like`.
- New option `vehicle_model` (on by default) to turn body type and appearance off.

## 0.3.17
- **Car details from Review and History:** the **✎ Fix** form now has make and model,
  colour and notes fields, so you can fill them in straight from a read. They're kept for
  the plate and shown on all its reads.
- **Older reads get a colour:** at start, reads saved before 0.3.16 have their car colour
  measured from the saved car picture, so the colour filter finds them too.
- The Fix form's checkbox is now labelled **My car (trusted)**, and the name field shows
  the plate's current name.

## 0.3.16
- **Car details** for your plates: in the Plates tab, **✎ Edit** sets the name, make and
  model, colour and notes.
- **Car colour** is measured from the car picture of every read (white, silver, grey,
  black, red, blue, ...). Not at night: infrared pictures have no colour.
- **Search and filter** in Review and History: the search box also finds the model,
  colour, notes and name; new filters for colour and emirate.
- Each card shows the car's model, colour and your notes. Home Assistant gets
  `vehicle_colour`, `make_model`, `plate_colour` and `notes` as attributes.

## 0.3.15
- **Live** tab: the live view of your cameras, from Frigate, with the last plate read on
  that camera underneath. Works in the Home Assistant app (Frigate's address doesn't have
  to be reachable from your phone). Falls back to one picture a second if the connection
  can't keep a stream open. Only the cameras set in the options can be viewed.

## 0.3.14
- Long Abu Dhabi plates: the code and number are no longer read as one number
  ("50369" is now `Abu Dhabi 50 369`). The number right of the red logo is read on its
  own and the rest is the code. Only on plates with the red logo, so other plates are
  never split.

## 0.3.13
- Abu Dhabi plates are recognised even when the OCR misses the code (common on the short
  plate): the red logo is told apart from Ajman's red word by its shape.
- Red on a plate is never labelled as a plain emirate (Dubai...), even by a learned guess.
- The learned emirate check only starts once you have confirmed plates of at least two
  emirates. Before that it said "Dubai" for everything when all your samples were Dubai.

## 0.3.12
- Ras Al Khaimah plate redrawn from the real design: white plate, the stacked calligraphy
  logo (الخيمة rising over رأس) on the left with no English text, and a code as large as
  the number.

## 0.3.11
- Ras Al Khaimah plate drawn with its calligraphy logo (رأس الخيمة) on the left, like the
  real white plate, in both the long and short formats.

## 0.3.10
- Plate logos: Dubai's DUBAI wordmark (with the two dots under the U) and Fujairah's
  calligraphy (Aref Ruqaa font, built into the page, works on every device).

## 0.3.9
- Plate drawings redone to match the real designs: real proportions, and every part where it
  sits on the plate (Abu Dhabi's red logo, "AbuDhabi" script and U.A.E text; Umm Al Quwain's
  logo; Fujairah's calligraphy; tall narrow digits). Ras Al Khaimah is still drawn plainly.

## 0.3.8
- Plates are drawn in their emirate's design (Dubai, Abu Dhabi, Sharjah, Ajman, Umm Al
  Quwain, Ras Al Khaimah, Fujairah). The Learning tab shows the long and short design of
  each emirate.
- Emirate recognition knows the plate designs: red writing or a red logo on the plate means
  Ajman (letter code) or Abu Dhabi (number code), from the first car, with nothing learned
  yet. Shown as `emirate via plate-design`. A red car or a colour cast does not count.

## 0.3.7
- **✎ Rename** in the Plates tab. Renaming never changes whether a plate is trusted.
- A name set in the UI is no longer overwritten by `known_plates` in the options on
  restart.
- The Plates table scrolls sideways on phones, so the buttons can always be reached.

## 0.3.6
- Same-number plates: the name now shows each candidate's code, e.g.
  `My car (A) or Car 2 (B)`, so a mix-up in the registered names is easy to spot.

## 0.3.5
- **🗑 Delete** button on every read (Review and History): tap twice to delete the read
  and its pictures. What the add-on already learned from it is kept; registered plates
  are not affected.

## 0.3.4
- If the app is still showing an old cached page, saving a fix now says "This page is out
  of date… reload" instead of the misleading "Plate number must be 1-5 digits".

## 0.3.3
- The panel page is never cached, so the Home Assistant app always loads the current UI
  after an update (an old cached page kept the 0.3.1 Fix bug alive).
- The panel shows the add-on version next to its title.

## 0.3.2
- **Fix:** saving a correction with **✎ Fix** always failed with "Plate number must be
  1-5 digits". The form read the plate badge instead of the input boxes.

## 0.3.1
- Same-number plates: a learned misread (e.g. `62345 → B 12345`) or a near miss without
  any letters no longer picks one of several registered plates that share the number.

## 0.3.0
- **Fix:** when two registered plates share a number (e.g. `A 12345` and `B 12345`) and
  only the number was read, the add-on used to pick one of them (via a learned misread or
  the exact-number rule) and could mark it `known`. It now reports both (`name: "My car or
  Car 2"`, `possible: [...]`), with `known: false`.

## 0.2.9
- Plate image entities always get a picture: when no plate crop exists (for example only
  Frigate's LPR text read the plate), the car picture is published instead. Before this,
  the image entities could stay empty.
- The car picture is kept even for frames where no plate was found.
- A trusted plate read with the exact number but no code is labelled `number` match
  instead of `fuzzy` (it was already `known: true`).

## 0.2.8
- Camera names in `cameras` are matched without regard to case (`driveway` matches
  Frigate's `Driveway`).

## 0.2.7
- Startup check: the log says whether Frigate is reachable, lists Frigate's cameras,
  warns about camera names that don't exist, and confirms pictures are received.
- Each vehicle event is logged ("car detected, reading plates" and the result, or
  "no plate found").

## 0.2.6
- Remembers the inference device that worked and tries it first on later starts, so the
  GPU errors from failed attempts are no longer printed on every start. All devices are
  tried again after an update or when `inference_device` changes.
- The add-on version is printed at startup.

## 0.2.5
- Intel GPU: if the plate detector fails to compile on the GPU (seen with some OpenVINO
  GPU plugin versions: "Reshape /end2end/Unsqueeze ... incompatible"), the add-on now
  tries the GPU in FP32, then the detector on the CPU with OCR on the GPU, before
  falling back to the CPU only.

## 0.2.4
- `cameras` also accepts Home Assistant camera entity IDs: `camera.driveway` is treated
  as the Frigate camera `driveway`.

## 0.2.3
- Fix install failure on current Supervisor versions ("apt-get: not found", exit code 127).
  The Supervisor ignored `build.yaml` and built on its Alpine base image. The Debian base
  is now set in the Dockerfile itself.

## 0.2.2 (security)
- **Fix: `known: true` is no longer granted on fuzzy matches.** Before this, a plate one
  similar character away from a trusted plate could trigger gate automations. Trust now
  needs an exact read, a confirmed alias, or the exact number with an unread code.
- The UI/API accepts only Home Assistant's ingress proxy under the Supervisor, and
  state-changing calls need a custom header (CSRF). Errors no longer leak internals.
- MQTT-supplied event IDs and camera names are escaped in Frigate URLs and MQTT topics.
- Image decoding is capped at 40 MP; `/share` is mounted read-only; `frigate_url` must be
  http(s).

## 0.2.1
- Checked against Frigate 0.18: also writes the corrected plate to the event's recognised
  licence plate (searchable in Frigate), and ignores Frigate echoing it back.
- Fix: Frigate's `lpr` updates no longer treat the owner name as plate text.
- Sub-label score is clamped to Frigate's accepted range.

## 0.2.0
- Intel GPU acceleration via OpenVINO (new `inference_device` option, default `auto`), with
  automatic fallback to OpenVINO-on-CPU and then plain CPU. OpenVINO on CPU alone is about
  1.8x faster than before with identical reads.
- Dubai plates: a digits-only read keeps the number whole instead of inventing a numeric code.

## 0.1.0
- First release: Frigate MQTT integration, UAE plate grammar, Abu Dhabi code-box re-read,
  multi-frame voting, learning from reviews (misread memory, character confusions, learned
  plates, emirate appearance), MQTT discovery entities, review UI, custom model training tool.
