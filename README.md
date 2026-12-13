# AI Rescue Truck: Autonomous Fire Detection, Navigation and Suppression

An Arduino-based firefighting truck that drives to a fire along the shortest obstacle-free path (**A\* search**), judges how severe the fire is with a **Random Forest** classifier, and puts it out with a servo-aimed water spray.

AI2002 Artificial Intelligence, Semester Project (Path B, Hardware), Group 25, FAST NUCES Islamabad, Fall 2026.

![Status](https://img.shields.io/badge/status-prototype-orange) ![Arduino](https://img.shields.io/badge/Arduino-Uno-00979D) ![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB) ![License](https://img.shields.io/badge/code-MIT-green)

## Demo

| | |
|---|---|
| Demo video | **ADD YOUR VIDEO LINK HERE** (YouTube unlisted or Google Drive) |
| Project report | [docs/AI_Rescue_Truck_Report.pdf](docs/AI_Rescue_Truck_Report.pdf) |

<!-- Put a photo or GIF of the truck here:  ![The truck](docs/media/truck.jpg) -->

## How it works

```
Laptop (Python)                                  Truck (Arduino Uno)
 grid map -> A* path -> move commands  --USB-->  L298N drives 4 motors cell by cell
 average sensor readings  <--USB--               3 flame sensors + MQ-2 smoke sensor
 Random Forest: no fire / small / large          flame tracking + servo sweep
 choose spray time (6 s or 30 s)       --USB-->  relay switches the water pump
```

1. The laptop stores an 8 x 10 grid with obstacle cells. You give the truck's start cell and the fire cell.
2. **A\*** (Manhattan heuristic, 4 directions) plans the shortest route and is re-run after every move.
3. The route becomes timed commands, for example `F,900` (one cell forward) and `R,1200` (90 degree turn).
4. Next to the fire, the laptop reads the sensors 15 times and averages them into `flame_norm` and `smoke_norm` (0 to 1).
5. The **Random Forest** returns *no fire*, *small fire* or *large fire*.
6. Small fire: spray for up to 6 s. Large fire: up to 30 s. No fire: nothing.
7. The Arduino aims at the flame (turns until the centre sensor sees it), sweeps the servo 50 to 130 degrees and sprays until the flame has been gone for 1.5 s.

## AI techniques

| Technique | Use |
|---|---|
| A\* informed search | Shortest obstacle-free route on the grid |
| Random Forest (compared with Decision Tree and kNN) | Fire severity classification |
| Feature engineering | Sensor readings scaled to 0..1, log scale for smoke |
| Reactive agent rules (Arduino) | Aim at and spray the flame |

## Hardware

| Part | Role |
|---|---|
| Arduino Uno R3 | Controller |
| L298N driver + 4WD chassis with 4 TT motors | Movement |
| 3 x 18650 battery pack with switch | Motor power (L298N 5 V output feeds the 5 V rail) |
| 3 flame sensors (2 x HW-072, 1 x P103) | Flame left / centre / right |
| MQ-2 smoke sensor | Smoke level |
| Relay module + mini water pump + tube, nozzle, bottle | Extinguishing |
| 9 V battery | Pump supply |
| Tower Pro MG90S servo | Nozzle aiming |

Bought but **not used** in the final build: HC-05 Bluetooth module, LM2596 buck converter.

### Pin map

| Arduino pin | Connected to |
|---|---|
| D11, D10, D9 | L298N ENA, IN1, IN2 (right motors, OUT1/OUT2) |
| D8, D7, D6 | L298N IN3, IN4, ENB (left motors, OUT3/OUT4) |
| A0, A1, A2 | Flame sensors left, centre, right |
| A3 | MQ-2 AO (smoke level) |
| D2 | MQ-2 DO (connected, unused) |
| D5 | Servo signal |
| D12 | Relay IN (active LOW) |
| D3, D4 | Reserved for an optional HC-05 (RX, TX) |

The right motors are wired with reversed polarity, so the sketch sets `RIGHT_REVERSED = true`.

## Repository layout

```
ai-rescue-truck/
  README.md
  requirements.txt
  arduino/rescue_truck/rescue_truck.ino    Arduino sketch
  python/train_model.py                    trains and compares the models
  python/rescue_controller.py              A*, serial link, classifier, mission
  python/fire_model.joblib                 trained Random Forest
  python/data/                             Zenodo files go here (see below)
  python/results/                          confusion matrices and comparison plot
  docs/                                    report PDF, wiring diagrams, media
```

## Quick start

### 1. Install

```
pip install -r requirements.txt
```

### 2. Dataset

Download `flame_sensor.xlsx` and `smoke_sensor.xlsx` from Zenodo: <https://doi.org/10.5281/zenodo.6616632> and put them in `python/data/`.

### 3. Train (optional, the trained model is included)

```
cd python
python train_model.py
```

Prints the model comparison and saves `fire_model.joblib` and `results/`.

### 4. Try it with no hardware

```
python rescue_controller.py --simulate --start 7,0 --fire 1,8 --sim-flame 250 --sim-smoke 600
```

### 5. Upload the Arduino sketch

Open `arduino/rescue_truck/rescue_truck.ino` in Arduino IDE, select Arduino Uno and your port, and upload.

### 6. Run on the truck

Close the Serial Monitor, check the port in Arduino IDE (Tools, Port), then:

```
python rescue_controller.py --port COM6 --start 7,0 --fire 1,8
```

### Calibrate first

Edit the top of `rescue_controller.py`:

| Setting | Meaning | Our value |
|---|---|---|
| `CELL_MS` | ms of driving for one grid cell | 900 |
| `TURN90_MS` | ms of turning for 90 degrees | 1200 |
| `OBSTACLES` | blocked cells (row, col) | see file |

These depend on your floor and battery charge. Recalibrate with charged batteries.

## Serial commands

One text line per command at 9600 baud. The Arduino answers `OK` when finished.

| Command | Action |
|---|---|
| `F,ms` `B,ms` `L,ms` `R,ms` | Move or turn for `ms` milliseconds |
| `S` | Stop motors, pump and fan |
| `Q` | Reply `D,left,centre,right,smoke` with raw readings |
| `A,ms` | Auto-fight: aim, spray, stop after the time limit |
| `FAN,ms` | Run an optional fan on D13 |

Normal flame readings are about 1020 and a flame is anything below 850.

## Results

| Model | Macro-F1 | Precision | Recall |
|---|---|---|---|
| Random Forest | **0.957** | 0.964 | 0.956 |
| Decision Tree | 0.948 | 0.949 | 0.956 |
| kNN | 0.901 | 0.942 | 0.889 |

Grouped 5-fold cross-validation (blocks of one minute) on 17,913 samples: 17,865 no fire, 33 small, 15 large.

A\* returned the optimal path length (checked against breadth-first search) on all 5 solvable test layouts and correctly reported no route when the fire cell was enclosed.

Hardware run on the truck: 13 forward commands and 1 turn command along a 14-step planned route to the cell next to the target, with the sensors read at the end and the correct answer *no fire* when nothing was burning.

## Limitations

- The dataset has **no severity labels**. We derived them from how far the readings deviate from normal (thresholds 0.30 and 0.65). High scores show the model learned this rule, not that it measures real fire size.
- Only 48 fire samples exist, from one triggering session, recorded with different sensors from the truck's. Truck readings are rescaled to 0..1 by calibration constants.
- Position is tracked by counting timed moves, so errors build up. There is no onboard obstacle sensor, so obstacles must be marked in the grid.
- The laptop is connected by a USB cable. Wireless (HC-05) is future work.
- A camera mode (OpenCV colour tracking) is in the code but was not part of the reported runs.
- Quantitative live-flame extinguishing trials are not reported.
- Prototype only. It is not a certified fire-safety device. Test with a small candle in a metal tray, with water and an adult nearby.

## Future work

Bluetooth link, onboard obstacle sensing, wheel encoders or camera position correction, a classifier trained on the truck's own labelled readings (`python rescue_controller.py --port COM6 --collect`, then `python train_model.py --truck-csv truck_data.csv`), and a thermal camera.

## Team

Group 25, Section B, FAST NUCES Islamabad

- Ibrahim Tahir
- Sajal Ishtiaq
- Fahad Shoaib

## Credits and licence

- Code: MIT licence.
- Dataset: Maltezos, E., Petousakis, K., Karagiannidis, L., Dadoukis, A., Ouzounoglou, E. (2022). *Fire, smoke and gas leakage detection Dataset*. Zenodo. <https://doi.org/10.5281/zenodo.6616632> (CC BY 4.0).
- A\*: Hart, Nilsson and Raphael (1968). Random Forest: Breiman (2001). scikit-learn: Pedregosa et al. (2011).
