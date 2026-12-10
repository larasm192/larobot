# Larobot

Larobot combines an ESP32-S3-CAM with an INMP441 microphone, an ESP32 OLED
controller, and a Python sensing pipeline. The Python application:

- receives a camera MJPEG stream and detects faces, hands, open palms, and waves;
- receives mono 16 kHz PCM audio over UDP and analyses RMS, tempo, lyrics, and
  lyric emotion;
- shares all measurements through a thread-safe sensor state;
- maps sensor state to facial expressions, servo movements, and behaviour
  transitions;
- writes changed sensor/behaviour snapshots to `sensor_log.csv`; and
- optionally presents the state in a PySide6 live dashboard.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/main.py` | Application entry point and thread orchestration |
| `src/camera/` | ESP32 stream reader, MediaPipe detection, FPS, presence, and wave logic |
| `src/audio/` | UDP PCM receiver, tempo/features, transcription, and lyric emotion |
| `src/integration/` | Shared sensor state, behaviour engine, OLED UDP client, and CSV logging |
| `src/dashboard/` | Optional PySide6 live monitor |
| `src/experiments/` | Standalone audio, camera, transcription, and tempo experiments |
| `models/` | MediaPipe, TempoCNN, and hand/face model files |
| `tests/` | Focused unit tests |
| `esp-32-camera/` | ESP32-S3-CAM firmware for Wi-Fi, MJPEG, and INMP441 streaming |
| `esp-32-oled/` | ESP32 OLED face and servo firmware |

## Hardware and network assumptions

The firmware and Python code currently assume this local network layout:

| Device/component | Default address or port | Configuration |
| --- | --- | --- |
| ESP32-S3-CAM camera and INMP441 | `192.168.1.62`, HTTP port `80`, stream `/stream` | `esp-32-camera/src/wifi_setup.cpp` and `src/camera/camera.py` |
| Python host microphone destination | `192.168.1.130:9999` | `esp-32-camera/src/mic_init.cpp` |
| Python audio listener | UDP `9999`, sender must be `192.168.1.62` | `src/audio/key_config.py` and `src/audio/udp_audio.py` |
| OLED ESP32 | UDP `10000` | Set `LAROBOT_OLED_HOST` for the Python host |

Before deployment, change every hard-coded address to match the actual router,
ESP32s, and Python host. Keep the devices on the same network and reserve or
assign the addresses consistently.

The ESP32-S3-CAM firmware has a fixed IP in `wifi_setup.cpp`. The Python
camera reader and UDP audio sender additionally filter or target fixed
addresses, so changing one address without updating the other components will
break sensing.

## Python setup

Use Python 3.11, as recorded in `.tool-versions`, and run commands from the
repository root.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

The virtual environment may not contain every package needed by all audio
experiments. If an import reports a missing module, install that package into
the same `.venv`; the active runtime uses MediaPipe, OpenCV, NumPy, SoundDevice,
librosa, Essentia TensorFlow, faster-whisper, Transformers, Torch, and PySide6.

The project includes the required model files under `models/`:

- `models/blaze_face_short_range.tflite`
- `models/hand_landmarker.task`
- `models/deeptemp-k16-3.pb`

The lyric emotion and Whisper components download additional pretrained assets
on first use, so the first audio run requires network access and available disk
space/cache storage.

## Flash the ESP32-S3-CAM

1. Install PlatformIO Core and connect the ESP32-S3-CAM over USB.
2. Create the ignored local Wi-Fi header:

   ```sh
   cp esp-32-camera/src/secrets.example.h esp-32-camera/src/secrets.h
   ```

3. Edit `esp-32-camera/src/secrets.h` and replace both placeholders.
4. Confirm the static camera IP in `esp-32-camera/src/wifi_setup.cpp`, the
   INMP441 I2S pins and sample rate in `esp-32-camera/src/mic_init.cpp`, and
   the Python host address (`PC_IP`) used for UDP audio.
5. Build and upload:

   ```sh
   pio run -d esp-32-camera -t upload
   pio device monitor -d esp-32-camera
   ```

The serial monitor reports the camera IP and starts:

- the MJPEG stream at `http://<CAMERA_IP>/stream`;
- the still-image endpoint at `http://<CAMERA_IP>/capture`; and
- INMP441 UDP audio to `<PC_IP>:9999`.

The INMP441 wiring is configured as I2S:

| INMP441 | ESP32-S3-CAM |
| --- | --- |
| SCK | GPIO 42 |
| WS | GPIO 40 |
| SD | GPIO 41 |
| GND | GND |
| VDD | 3.3 V |

Keep the L/R pin tied to GND for left-channel mono input.

## Run Larobot

Start the ESP32 camera firmware and microphone stream first, then run:

```sh
LAROBOT_OLED_HOST=<OLED_IP> .venv/bin/python -m src.main
```

`LAROBOT_OLED_HOST` is optional. When it is absent or set to an empty string,
the OLED/servo output is disabled. If it has the default application address
or another value, Larobot validates it as an IPv4 address and sends UDP
commands to port `10000`.

Without the dashboard, Larobot opens the standalone OpenCV window. Press `q`
in that window or Ctrl+C to stop. With the dashboard:

```sh
LAROBOT_OLED_HOST=<OLED_IP> .venv/bin/python -m src.main --dashboard
```

The dashboard embeds the ESP32 camera feed and displays shared sensor snapshots,
vision/audio measurements, behaviour state, and output commands. It does not
change the sensing or device behaviour.

### Sensor log

Each run creates or replaces `sensor_log.csv` in the current working directory.
It records:

- timestamped audio features, BPM/confidence, lyrics, and lyric emotion;
- timestamped face, performer-presence, hand, palm, and wave measurements;
- musical, social, arrival, movement, and overall behaviour values; and
- behaviour transitions and the reason they occurred.

Missing measurements are stored as empty CSV fields. Only changed snapshots
or behaviour transitions are written, sampled at a 4 Hz maximum.

## Live dashboard

PySide6 is included in `requirements.txt`. Launch it with `--dashboard`:

```sh
.venv/bin/python -m src.main --dashboard
```

The dashboard shows separate camera acquisition, vision-processing, and
dashboard-preview FPS values. Preview throttling affects only the preview rate.
Confirmed BPM is subject to a 70% confidence cutoff; lower-confidence tempo
estimates are labelled tentative and omitted from the confirmed tempo graph.

Face detections are debounced: 0.5 seconds of continuous detections confirm
performer arrival, while 2 seconds of continuous absence confirm departure.
Confirmed arrival displays `SURPRISED` for 3 seconds. A wave acknowledgement
can take priority while active; normal lyric emotion selection resumes after
the acknowledgement or arrival response expires.

## Wave recognition

Wave detection uses the middle-finger tip landmark of an open-palm hand. It
keeps 1.5 seconds of positions and chooses whichever of the horizontal or
vertical image axes has the greater movement range. A movement segment requires
at least 0.035 of normalised landmark-axis change. Recognition requires at least
four alternating segments. The detector enforces a 2-second cooldown and keeps
a confirmed wave active for 0.6 seconds after its qualifying movement.
Thresholds are in `src/camera/wave_detector.py`.

## Behaviour and servo logic

The behaviour engine keeps musical expression, social acknowledgement, arrival
response, and movement independent.

- Audio activity/quiet analysis uses RMS and may start/stop dance motion.
- After activity is detected, 3 seconds below `MIN_RMS` starts a 5-second dance.
- Startup silence and continued quiet do not repeat a dance.
- New playback activity cancels and rearms the end-of-song dance cycle.
- Waving has acknowledgement priority but does not trigger or extend a dance.
- OLED expressions and servo commands are separate UDP messages.

The response timing and thresholds are in:

- `src/integration/behaviour_engine.py`
- `src/audio/feature_logger.py`
- `src/audio/key_config.py`

## OLED and servo controller

The OLED face and arm servos are driven by a separate ESP32 development board,
not the ESP32-S3-CAM.

### Wiring

Connect the SH1106G OLED to the ESP32:

| OLED | ESP32 |
| --- | --- |
| SDA | GPIO 21 |
| SCL | GPIO 22 |
| GND | GND |
| VCC | OLED breakout supply voltage |

Use 3.3 V-compatible I2C logic and address `0x3C`.

The SG90 arm servos use GPIO 18 and GPIO 19. Their neutral angles, limits,
wave/dance amplitudes, and periods are in `esp-32-oled/src/servo.h`. Power
servos from a regulated external 5 V supply, connect the supply ground to the
ESP32 ground, and do not power both servos from the ESP32 3.3 V output.

### Configure and flash

1. Install PlatformIO Core and connect the separate ESP32 board over USB.
2. Copy the OLED Wi-Fi example into the location included by firmware:

   ```sh
   cp esp-32-oled/include/secrets.example.h esp-32-oled/src/secrets.h
   ```

3. Edit `esp-32-oled/src/secrets.h` and replace the Wi-Fi placeholders.
4. Confirm the board target in `esp-32-oled/platformio.ini`. It currently uses
   `esp32doit-devkit-v1`.
5. Build and upload:

   ```sh
   pio run -d esp-32-oled -t upload
   pio device monitor -d esp-32-oled
   ```

If PlatformIO cannot select a port:

```sh
pio device list
pio run -d esp-32-oled -t upload --upload-port PORT
```

After Wi-Fi connects, the serial monitor prints the OLED ESP32 IP address.
Larobot sends expression commands (`LISTENING`, `HAPPY`, `SAD`, `ANGRY`,
`CONCERNED`, `SURPRISED`, `DISPLEASED`, `EXCITED`) and movement commands
(`WAVE`, `DANCE`, `STOP`) over UDP port `10000`.

The firmware retains and accepts a `BPM:` command format, but BPM does not
currently control servo movement and the Python application does not send BPM
commands.

## Staged hardware checklist

### Stage 1 - OLED firmware

- Confirm initialization starts in the neutral `LISTENING` face.
- Send `LISTENING`, `HAPPY`, `SAD`, `ANGRY`, `CONCERNED`, `SURPRISED`,
  `DISPLEASED`, and `EXCITED`; verify distinct eyes/mouth.
- Leave the board running to confirm blinking and expression changes during a
  blink.

### Stage 2 - Wi-Fi and UDP

- Confirm the board joins Wi-Fi and prints its IP.
- Send a command from another device on the same network:

  ```sh
  python3 -c 'import socket; s=socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.sendto(b"HAPPY", ("<OLED_IP>", 10000)); s.close()'
  ```

- Send `NOT_AN_EXPRESSION` and verify that the current face remains unchanged.
- Disconnect/reconnect Wi-Fi and confirm the board resumes UDP reception.

### Stage 3 - Python integration

```sh
LAROBOT_OLED_HOST=<OLED_IP> .venv/bin/python -m src.main
```

- Verify startup `LISTENING` and later behaviour expressions.
- Wave at the camera and verify a brief `EXCITED` acknowledgement.
- Verify the musical expression resumes after the acknowledgement.
- Confirm unchanged behaviour does not resend UDP commands.
- Confirm camera/audio processing continues and a song-end dance triggers only
  after the configured quiet period.

## Standalone experiments

Run the tempo detector while the main Larobot process is stopped:

```sh
.venv/bin/python -m src.experiments.librosa_tempo_detector
```

The experiment listens on UDP port `9999` and uses the same sender-IP filter
and sample rate as the main audio pipeline. Also available are:

- `src.experiments.record_audio` - record incoming UDP audio;
- `src.experiments.key_detector` - analyse the live key;
- `src.experiments.test_face` - run webcam face detection;
- `src.experiments.transcribe_test` - test transcription.

Inspect each module before use because some are development utilities rather
than application entry points.

## Tests

Run the focused suite:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The suite covers behaviour transitions, CSV logging, OLED UDP commands,
performer presence, FPS calculations, UDP reception, audio features, emotion
decision logic, and dashboard state.

## Troubleshooting

- **Camera does not connect:** verify `192.168.1.62` is reachable and `/stream`
  returns HTTP 200; update `ESP32Stream` and `wifi_setup.cpp` together.
- **No audio packets:** confirm the ESP32 `PC_IP`, host firewall, UDP `9999`,
  and sender IP `192.168.1.62`; the receiver rejects packets from other IPs.
- **No OLED output:** verify `LAROBOT_OLED_HOST`, Wi-Fi IP, UDP `10000`, and
  that the separate ESP32 serial monitor reports the listener.
- **Whisper, emotion, or tempo loading fails:** first-run model downloads need
  internet access and sufficient cache/disk space; keep model files in
  `models/` and package dependencies in `.venv`.
- **Port already in use:** stop Larobot before starting an audio experiment,
  since UDP `9999` cannot be shared by both processes.
- **Servo restarts or moves weakly:** use an external regulated supply and
  common ground; never use the ESP32 3.3 V pin for servo power.
