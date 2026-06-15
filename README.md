# GODS-EYE

### It watches. It identifies. It tracks. It tells you when something shouldn't be there.

---

## What Is It

A real-time, autonomous surveillance platform. Plug in a camera. It sees everything in the frame, figures out what each object is, locks onto it, tracks its movement, estimates how far away it is and how fast it's going, and screams at you when something behaves wrong.

50 objects at once. Persistent identities. Behavior analysis. Geolocated logging. All local. Zero cloud. Zero telemetry. Nobody else sees what you see.

---

## What It Sees

**28 classes. Ground and air.**

Person. Car. Truck. Bus. Motorcycle. Bicycle. Boat. Train. Dog. Horse. Sheep. Cow. Cat. Backpack. Umbrella. Handbag. Airplane. Helicopter. Drone. Bird. Balloon. Kite. Blimp. Parachute. Rocket. Satellite. UFO. Unknown.

Anything outside those gets classified anyway by a heuristic engine that reads position, size, and aspect ratio to make an educated guess. It's never blind.

---

## What It Does

### Persistent Tracking
Every object gets a unique ID and a Kalman-smoothed trajectory that survives occlusion, merge events, and brief disappearance. It loses something, predicts where it went, and picks it back up when it reappears. Seamless.

### Anomaly Detection
Seven independent analyzers running on every track, every frame:

| Flag | Catches |
|---|---|
| **Hovering** | Object parked in place with near-zero velocity |
| **Erratic** | Rapid, unpredictable direction changes |
| **Impossible Acceleration** | Delta-v that breaks physics |
| **Loitering** | Circular or oscillating path patterns |
| **Fast Approach** | Object closing distance to camera fast |
| **Stationary** | Something appeared and never moved |
| **Security-Relevant** | People, vehicles, or drones in the zone |

Each object gets an anomaly score 0.0 to 1.0. Above threshold, the box goes red, flags hit the HUD, and the alert system fires.

### Distance & Speed
No rangefinder. No lidar. Gods-Eye estimates real-world distance and speed from bounding box geometry, calibrated camera optics, and known object sizes. It's approximate — but calibrated, it's accurate enough to know if something is fifty meters away or five hundred.

### Sighting Database
Every detection, logged. SQLite. Full metadata — timestamp, GPS, class, confidence, position, velocity, estimated range, estimated speed, anomaly score, snapshot image path, trajectory history.

Search it. Filter it. Export it to JSON or CSV. It's all there.

### Alerts
Something anomalous hits the frame and Gods-Eye responds:
- **Sound** — alarm tone
- **Vibration** — Android haptics
- **Visual** — on-screen flash
- **Cooldown** — configurable so it doesn't spam you

### Recording & Snapshots
One tap to start recording. One tap to freeze the frame. Everything links back to the sighting log.

### GPS
Android pulls real GPS coordinates. Desktop accepts manual input or a GPS dongle. Every sighting is geotagged.

### Calibration
Tell Gods-Eye your camera's field of view and every distance estimate gets more accurate. Per-camera profiles. Persistent. Calibrate once, run forever.

---

## Architecture

```
gods_eye/
├── config.py           # 150+ parameters, 28 classes
├── platforms.py        # Android/Desktop auto-detect
├── detector.py         # YOLO ONNX + heuristic fallback
├── tracker.py          # SORT/ByteTrack multi-object engine
├── anomaly.py          # 7-behavior analysis
├── distance.py         # FOV-based distance/speed
├── database.py         # SQLite sighting log
├── recording.py        # Video + snapshots
├── gps.py              # GPS location services
├── alerts.py           # Sound/vibrate/flash
└── calibration.py      # Per-camera FOV profiles
```

Eleven modules. One system. No dependencies on external services.

---

## Deploy It

### Install
```
pip install numpy opencv-python-headless kivy
```

### Get Models
```
python download_models.py          # Default (nano on Android, small on desktop)
python download_models.py --all    # Everything
```

### Run
```
python gods_eye_app.py             # Full GUI
python gods_eye_app.py --no-ui     # Headless — pipe it, daemon it, forget it
python gods_eye_app.py --camera 1  # Second camera
python gods_eye_app.py --export-db sightings.json  # Dump the database
```

---

## Controls

Collapsible panels. Tap to expand. Tap to close. One open at a time.

| Panel | What's Inside |
|---|---|
| **DETECT** | Auto Detect, Focus, Unlock, Record, Snapshot |
| **DISPLAY** | Mode, Radar, Scanlines, Mirror, Theme, Detection Log |
| **CAMERA** | Focus, Exposure, White Balance, Zoom |
| **TUNE** | Confidence, NMS, IoU, Kalman Noise, Anomaly Threshold |
| **LOG** | Filter, Export JSON/CSV, Cleanup, Stats |

---

## Platforms

| Android | Desktop |
|---|---|
| Pydroid 3. GPS. Vibration. YOLOv8 nano. | Windows, Linux, macOS. Multi-camera. Larger models. Headless. |

Same code. Auto-configures on startup.

---

## Train Your Own Model

Extended classes need more data. Build it.

```
pip install ultralytics
python train_gods_eye.py --download   # Dataset config
python train_gods_eye.py --train      # Train
python train_gods_eye.py --export     # ONNX
```

Drop `gods_eye_v1.onnx` in the models folder. It activates automatically. No config changes. No rebuilds.

Datasets: VisDrone, DOTA, xView, Roboflow, or your own footage.

---

## Tune It

Everything lives in `gods_eye/config.py`. One file. No hunting.

| Parameter | Pull It Down | Push It Up |
|---|---|---|
| Confidence threshold | More detections, more noise | Fewer detections, cleaner |
| Track IoU | Stricter matching, more splits | Looser, tracks merge |
| Kalman process noise | Smoother, more lag | Snappier, jittery |
| Anomaly threshold | Everything flags | Only extreme behavior |

---

## Performance

50+ simultaneous tracks. YOLO runs once per frame, tracking runs every frame. Separate camera thread. Async database writes. SQLite WAL mode. It doesn't choke.

---

## 🥽 In Development: AI Glasses

I'm building a custom single-lens wearable device — a real Scouter. One eye. One display. Gods-Eye running live, projected into your field of view. Hands free. Look at the sky, see IDs, distances, and anomaly flags overlaid on everything you track.

Hardware design. Thermal management. Power optimization. It's all in progress.

This isn't a concept. It's being built.

---

## License

MIT. Do whatever you want with it.

---

## Stack

Python · Kivy · OpenCV · NumPy · YOLO ONNX · SQLite
