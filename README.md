# Night Driver Monitoring System — AI-Based Drowsiness Detection & Alert System

An open-source, **100% standalone, offline-capable** computer vision project built for live academic exhibition and demonstration at **Cambridge Institute of Technology — Department of Computer Science and Engineering (Community Mini Project)**.

After initial setup, this project runs **completely independently** on your MacBook with **no Antigravity, no paid APIs, no cloud services, and no internet connection required** — even Chart.js and the MediaPipe Face Landmarker model are bundled locally inside the project folder.

> **Educational Prototype Disclaimer:** This system is strictly an educational prototype for demonstration and learning. It is **not** a certified automotive safety system and the heuristic fatigue score is **not** a medically validated measurement.

---

## Team Members

| Name | USN / ID |
| --- | --- |
| **Gopal** | `1CX25CS056` |
| **Harshit** | `1CX25CS062` |
| **Sanket** | `DIP 27` |

**Cambridge Institute of Technology** — Department of Computer Science and Engineering

---

## Zero-Install Pure HTML / JS Version (Recommended — NO Python Needed!)

The entire project now runs **100% in your web browser** using HTML, CSS, JavaScript, bundled **MediaPipe WebAssembly** (`static/vendor/mediapipe/`), and bundled **Chart.js** (`static/vendor/chart.umd.min.js`) — **zero Python, zero Terminal, zero installation**.

- **Live Dashboard (One-Click):** `https://gopalbapakar619-blip.github.io/Night-Driver-Monitoring/dashboard.html`
- **Project Presentation Page:** `https://gopalbapakar619-blip.github.io/Night-Driver-Monitoring/`
- **Run locally in VS Code without Python:** Install the **Live Server** extension in VS Code, right-click `index.html` (or `dashboard.html`), and click **Open with Live Server**.
  *(Note: browsers block webcam/WebAssembly on plain `file://` double-clicks, so always use the GitHub Pages link or VS Code Live Server.)*

---

## Optional Python / Flask Version (macOS & VS Code)

### Option 1: Terminal (Recommended — 2 Commands)
```bash
cd Night-Driver-Monitoring
chmod +x setup.sh run.sh Launch_App.command
./setup.sh    # First-time install: creates .venv, installs packages, verifies assets, runs tests
./run.sh      # Starts Flask on port 8000 & opens the dashboard automatically
```

### Option 2: Double-Click One-Click Startup (macOS Finder)
1. After running `./setup.sh` once (or even before — `Launch_App.command` calls it automatically if needed), **double-click `Launch_App.command`** in Finder.
   - *First time only on macOS:* Right-click `Launch_App.command` → **Open** → **Open** (standard macOS Gatekeeper prompt for shell scripts).
2. Terminal opens, starts the local Flask server on port `8000`, and automatically launches the dashboard in your default browser.
3. Press **`Ctrl + C`** in the Terminal window to stop and release your webcam cleanly.

### Option 3: Inside VS Code (F5 One-Click Run)
1. Open the `Night-Driver-Monitoring` folder in **Visual Studio Code**.
2. VS Code automatically detects the pre-configured `.vscode/` files:
   - **`settings.json`** selects `${workspaceFolder}/.venv/bin/python` and enables `pytest`.
   - **`tasks.json`** adds one-click tasks via **Terminal → Run Task...**:
     - `1. Setup Environment (setup.sh)`
     - `2. Start Monitoring App (run.sh)` *(default build task: `Cmd + Shift + B`)*
     - `3. Run Automated Tests (pytest)` *(default test task)*
   - **`launch.json`** enables pressing **`F5`** to run & debug the server and auto-open the dashboard (`Run Night Driver Monitoring (Port 8000)`).

### CLI Flags (Optional)
```bash
python app.py --host 127.0.0.1 --port 8000 --camera 0 --open-browser
```
You can also override via environment variables:
```bash
PORT=8080 CAMERA_INDEX=1 ./run.sh
```

---

## Standalone / Offline Guarantee

| Component | How It Runs After Setup |
| --- | --- |
| Computer Vision & AI | Local Python + OpenCV + MediaPipe + bundled `models/face_landmarker.task` |
| Real-Time Graphs | Local bundled `static/vendor/chart.umd.min.js` (zero CDN calls) |
| Typography & Styling | Native macOS SF Pro / SF Mono + system fallbacks (zero Google Fonts network calls) |
| Warning Beeps & Voice | Browser Web Audio API & SpeechSynthesis (100% local, zero MP3 downloads) |
| Video Processing | 100% in local RAM — zero facial images saved, zero cloud uploads |
| Antigravity / Paid APIs | **None required** |

---

## Project Structure

```text
Night-Driver-Monitoring/
├── app.py                  # Flask server (port 8000), CLI flags, MJPEG stream, APIs, CSV/JSON export
├── detector.py             # OpenCV webcam, CLAHE/gamma night mode, MediaPipe, EAR/MAR, PnP, mesh UI
├── fatigue.py              # Elapsed-time FSM, blink cycles, yawns, PERCLOS, heuristic fatigue score
├── requirements.txt        # Compatible Python dependencies (macOS Apple Silicon, Intel & Linux)
├── setup.sh                # First-time setup script (.venv, deps, local assets, pytest verification)
├── run.sh                  # One-click launcher (auto-setup if needed, opens browser, releases webcam)
├── start.sh                # Compatibility wrapper delegating to run.sh
├── Launch_App.command      # macOS Finder double-click launcher
├── LICENSE                 # MIT License + third-party attributions
├── README.md               # Complete setup, architecture, troubleshooting & verification guide
├── .gitignore
├── .vscode/
│   ├── settings.json       # Pre-selected .venv interpreter & pytest discovery
│   ├── launch.json         # F5 Run/Debug profiles (port 8000, alt camera, pytest)
│   ├── tasks.json          # One-click Setup, Start & Test tasks
│   └── extensions.json     # Recommended Python extensions
├── models/
│   └── face_landmarker.task # Official MediaPipe Face Landmarker model (bundled locally)
├── templates/
│   ├── index.html          # Project presentation & viva website (/)
│   └── dashboard.html      # Live automotive monitoring dashboard (/dashboard)
├── static/
│   ├── style.css           # Red & White automotive cockpit design system (offline native fonts)
│   ├── script.js           # Controls, polling, Web Audio API alarms, voice, LED, modals
│   ├── charts.js           # 6 real-time Chart.js graphs + full-screen view
│   └── vendor/
│       └── chart.umd.min.js # Bundled Chart.js 4.4.3 (offline)
├── arduino/
│   └── driver_alert.ino    # Optional external red LED & buzzer sketch
├── reports/                # Saved CSV & JSON exports from real sessions
└── tests/
    └── test_system.py      # Automated pytest verification suite (14 tests)
```

---

## Key Features

- **Real-Time Face Landmark Mesh** (MediaPipe 478-point topology, Tasks API with legacy `solutions.face_mesh` fallback): **Green** (alert), **Yellow** (warning/fatigue/yawn/looking away), **Red** (drowsiness/emergency), with ON/OFF toggle.
- **Elapsed-Time Eye Closure Detection (EAR)**: Normal blinks ignored for alarm; **1.0s** Yellow warning, **2.0s** Red warning + continuous beep, **3.0s** Emergency warning; alarm stops **immediately** when eyes reopen.
- **Complete Cycle Counter**: Each `Open → Closed → Open` cycle counted exactly once (blinks, cycles, BPM, long closures, current/longest/avg duration, rolling 60s PERCLOS excluding missing-face frames).
- **Yawn Detection (MAR)**: Inner lip tracking (`13, 14, 82, 87, 312, 317, 78, 308`), sustained ≥ 1.2s opening filters talking, counts once per yawn, triggers **`YAWNING DETECTED – TAKE A BREAK`** at 3 yawns in 60s.
- **Night Mode Enhancement**: Luminance monitoring + adaptive Gamma LUT + CLAHE (Auto / On / Off), honest insufficient-light warning explaining infrared hardware is needed in complete darkness.
- **6 Real-Time Chart.js Graphs (Rolling 60s)**: EAR, MAR, Blink Frequency (BPM), Yawn Count, Eye Closure Duration (ms), Estimated Fatigue Score (0–100) — each expandable to full screen with threshold lines.
- **Explainable Heuristic Fatigue Score (0–100)**: `PERCLOS(30) + ClosureDuration(30) + Yawns60s(15) + LongClosures60s(15) + BlinkAnomaly(10)`.
- **Head Pose & Missing Face Safety**: 6-point `cv2.solvePnP` pauses eye alarms during steep head turns; missing face frames never count as closed eyes.
- **Personal 3-Second Calibration**, timestamped alert history, CSV & JSON report export, Web Audio API beep + optional voice warning, and optional Arduino red LED/buzzer support.

---

## Automated Tests & Physical Webcam Verification

Run automated tests anytime:
```bash
source .venv/bin/activate
pytest -v
```

| Scenario | Automated (`pytest`) | Physical MacBook Webcam Check |
| --- | --- | --- |
| EAR & MAR math formulas | Verified | Recommended |
| Normal open eyes (green, no alarm) | Verified | **Verify live** |
| Normal blinking (counted once, no alarm) | Verified | **Verify live** |
| 1s Yellow / 2s Red + Beep / 3s Emergency | Verified (monotonic clock) | **Verify live** |
| Eyes reopened stops alarm immediately | Verified | **Verify live** |
| Multiple eye closure cycles (no double-count) | Verified | **Verify live** |
| Single & repeated yawns (3 in 60s alert) | Verified | **Verify live** |
| Missing face (never counted as closed eyes) | Verified | **Verify live** |
| Looking away (head pose pauses eye alarm) | Verified | **Verify live** |
| Low-light CLAHE + gamma brightening | Verified (synthetic dark frame) | **Verify in dim room** |
| Personal driver calibration | Verified | **Verify live** |
| Audible beep & voice alert (Web Audio API) | Manual (`Test Alarm` button) | **Verify speakers** |
| Offline Chart.js graphs & modals | Verified | **Verify visually** |
| Counter reset & CSV / JSON report export | Verified | Recommended |

---

## Optional Arduino Hardware Integration

Hardware is **completely optional**. Wire an Arduino Uno/Nano:
- **Pin 8** → Red LED (+ 220 Ω resistor) → GND
- **Pin 9** → Yellow LED (+ 220 Ω resistor) → GND *(optional)*
- **Pin 10** → Active Piezo Buzzer → GND

Flash `arduino/driver_alert.ino`, install `pip install pyserial`, then connect your serial port (e.g., `/dev/cu.usbmodem14101`) inside the dashboard **Settings** modal.

---

## Troubleshooting (macOS)

- **Webcam permission denied:** Open **System Settings → Privacy & Security → Camera**, enable access for **Terminal** and **Visual Studio Code**, restart the terminal/VS Code, and click **Start Monitoring**.
- **Wrong camera selected (e.g., iPhone Continuity Camera):** Run `CAMERA_INDEX=1 ./run.sh` (or pick *Run with Alternate Camera (Index 1)* in VS Code Run & Debug).
- **Port 8000 already in use:** Run `PORT=8080 ./run.sh`.
- **Gatekeeper blocks `Launch_App.command`:** Right-click `Launch_App.command` → **Open** → **Open** once (or run `xattr -d com.apple.quarantine Launch_App.command setup.sh run.sh`).
- **No sound from alarm:** Click **Start Monitoring** or **Test Alarm** once to unlock browser audio, and check the volume slider isn't at `0%`.
- **Complete darkness:** Software CLAHE & gamma correction improve dim light, but standard RGB laptop cameras cannot see in total darkness without an IR camera and IR LED illuminator.

---

## License

Original project code is released under the **MIT License** (see [`LICENSE`](LICENSE)). Third-party components retain their respective open-source licenses (OpenCV Apache 2.0, MediaPipe Apache 2.0, NumPy BSD 3-Clause, Flask/Werkzeug BSD 3-Clause, Chart.js MIT).
