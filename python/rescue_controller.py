"""
AI Rescue Truck - laptop-side brain
  1. A* finds the shortest obstacle-free route on a grid map
  2. Commands are sent to the Arduino over Bluetooth (HC-05)
  3. At the fire, sensors are read -> Random Forest -> severity -> extinguish plan

Examples
  Test with NO hardware:   python rescue_controller.py --simulate --start 7,0 --fire 1,8
  Real truck, manual map:  python rescue_controller.py --port COM5 --start 7,0 --fire 1,8
  Real truck + camera:     python rescue_controller.py --port COM5 --camera 0
  Collect training data:   python rescue_controller.py --port COM5 --collect
Cells are written  row,col  (row 0 = top of the map).
"""
import argparse, heapq, sys, time, csv
import numpy as np

# ===================== EDIT THESE =====================
ROWS, COLS = 8, 10
OBSTACLES = {(3, 2), (3, 3), (3, 4), (4, 6), (5, 6), (2, 7)}   # cells blocked by objects

CELL_MS = 900        # ms of driving that moves the truck ONE cell (calibrate!)
TURN90_MS = 1200     # ms of turning that rotates the truck 90 degrees (calibrate!)
START_HEADING = 0    # 0=up(north) 1=right(east) 2=down(south) 3=left(west)

FLAME_IDLE = 1010    # analog reading with no fire
FLAME_RANGE = 800    # idle minus the reading of a very strong flame
SMOKE_RANGE = 400   # rise in MQ-2 analog reading counted as "full" smoke (log scale, like training)
HAS_FAN = False      # set True once the fan is wired to pin 13

# camera colours (HSV) - a BLUE sticker on the truck, an ORANGE/RED marker for the fire
TRUCK_HSV = ((100, 120, 70), (130, 255, 255))
FIRE_HSV = ((5, 150, 150), (20, 255, 255))
# ======================================================

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]     # up, right, down, left


# ---------------------------- A* ----------------------------
def astar(start, goal, obstacles=OBSTACLES, rows=ROWS, cols=COLS):
    """4-direction A* with Manhattan-distance heuristic. Returns list of cells or None."""
    h = lambda c: abs(c[0] - goal[0]) + abs(c[1] - goal[1])
    open_heap = [(h(start), 0, start)]
    came, g = {start: None}, {start: 0}
    while open_heap:
        _, cost, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur); cur = came[cur]
            return path[::-1]
        if cost > g[cur]:
            continue
        for dr, dc in DIRS:
            n = (cur[0] + dr, cur[1] + dc)
            if not (0 <= n[0] < rows and 0 <= n[1] < cols) or n in obstacles:
                continue
            ng = cost + 1
            if ng < g.get(n, 1e9):
                g[n], came[n] = ng, cur
                heapq.heappush(open_heap, (ng + h(n), ng, n))
    return None


def show_map(path=None, truck=None, fire=None):
    path = set(path or [])
    for r in range(ROWS):
        line = ""
        for c in range(COLS):
            cell = (r, c)
            ch = "#" if cell in OBSTACLES else "."
            if cell in path: ch = "*"
            if cell == truck: ch = "T"
            if cell == fire: ch = "F"
            line += ch + " "
        print(line)
    print()


# ------------------------- hardware link -------------------------
class Link:
    def __init__(self, port):
        import serial
        self.s = serial.Serial(port, 9600, timeout=0.5)
        time.sleep(5)   # opening the port resets the Arduino; wait for its 2 s startup delay
        self.s.reset_input_buffer()

    def _readline(self):
        return self.s.readline().decode(errors="ignore").strip()

    def send(self, cmd, wait=8.0):
        print("  ->", cmd)
        self.s.write((cmd + "\n").encode())
        end = time.time() + wait
        while time.time() < end:
            r = self._readline()
            if r == "OK":
                return True
        print("  !! no OK from Arduino")
        return False

    def sample(self):
        """returns (flameL, flameC, flameR, smoke)"""
        self.s.reset_input_buffer()
        self.s.write(b"Q\n")
        end = time.time() + 2
        while time.time() < end:
            r = self._readline()
            if r.startswith("D,"):
                try:
                    return tuple(int(x) for x in r.split(",")[1:5])
                except ValueError:
                    pass
        return None


class FakeLink:
    def __init__(self, flame, smoke):
        self.flame, self.smoke, self.calls = flame, smoke, 0
    def send(self, cmd, wait=0):
        print("  -> (sim)", cmd); return True
    def sample(self):
        self.calls += 1
        if self.calls <= 10:                      # first 10 = clean-air calibration
            return (1010, 1010, 1010, 100)
        return (1010, self.flame, 1010, self.smoke)


# ------------------------- ML severity -------------------------
def to_features(samples, smoke_base):
    a = np.array(samples, dtype=float)
    flame = FLAME_IDLE - a[:, :3].min(axis=1)
    smoke = a[:, 3] - smoke_base
    f = np.clip(flame / FLAME_RANGE, 0, 1).mean()
    s = np.clip(np.log1p(np.clip(smoke, 0, None)) / np.log1p(SMOKE_RANGE), 0, 1).mean()
    return f, s


def read_averaged(link, n=15):
    out = []
    for _ in range(n):
        v = link.sample()
        if v: out.append(v)
        time.sleep(0.1)
    return out


# ------------------------- camera (optional) -------------------------
def blob_cell(frame, hsv_range):
    import cv2
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_range[0]), np.array(hsv_range[1]))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 80: return None
    x, y, w, h = cv2.boundingRect(c)
    H, W = frame.shape[:2]
    cx, cy = x + w // 2, y + h // 2
    return (min(ROWS - 1, cy * ROWS // H), min(COLS - 1, cx * COLS // W))


def camera_locate(cap):
    """Shows live view; press SPACE to accept the detected truck+fire cells, Q to quit."""
    import cv2
    while True:
        ok, frame = cap.read()
        if not ok: return None, None
        t, f = blob_cell(frame, TRUCK_HSV), blob_cell(frame, FIRE_HSV)
        H, W = frame.shape[:2]
        for r in range(1, ROWS): cv2.line(frame, (0, r * H // ROWS), (W, r * H // ROWS), (90, 90, 90), 1)
        for c in range(1, COLS): cv2.line(frame, (c * W // COLS, 0), (c * W // COLS, H), (90, 90, 90), 1)
        cv2.putText(frame, f"truck={t} fire={f}  SPACE=accept", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
        cv2.imshow("AI Rescue Truck", frame)
        k = cv2.waitKey(30) & 0xFF
        if k == ord(" ") and t and f: return t, f
        if k == ord("q"): return None, None


# ------------------------- motion -------------------------
def turn_to(link, heading, want):
    d = (want - heading) % 4
    if d == 1: link.send(f"R,{TURN90_MS}")
    elif d == 2: link.send(f"R,{2 * TURN90_MS}")
    elif d == 3: link.send(f"L,{TURN90_MS}")
    return want


def drive_to_fire(link, start, fire, heading, cap=None):
    pos = start
    while True:
        path = astar(pos, fire)
        if path is None:
            print("No obstacle-free route to the fire!"); return None, heading
        print(f"A* route ({len(path) - 1} steps):", path)
        show_map(path, pos, fire)
        if len(path) <= 2:            # next to the fire
            want = DIRS.index((fire[0] - pos[0], fire[1] - pos[1])) if len(path) == 2 else heading
            heading = turn_to(link, heading, want)
            return pos, heading
        nxt = path[1]
        want = DIRS.index((nxt[0] - pos[0], nxt[1] - pos[1]))
        heading = turn_to(link, heading, want)
        link.send(f"F,{CELL_MS}")
        pos = nxt                                  # dead reckoning
        if cap is not None:                        # correct position with the camera
            ok, frame = cap.read()
            if ok:
                seen = blob_cell(frame, TRUCK_HSV)
                if seen and seen != pos:
                    print(f"  camera correction {pos} -> {seen}"); pos = seen


# ------------------------- mission -------------------------
def mission(link, model_bundle, start, fire, cap=None):
    print("\nCalibrating smoke baseline (keep truck away from smoke)...")
    base = read_averaged(link, 10)
    smoke_base = float(np.mean([b[3] for b in base])) if base else 0.0

    pos, heading = drive_to_fire(link, start, fire, START_HEADING, cap)
    if pos is None: return
    print("Arrived. Reading fire sensors...")
    samples = read_averaged(link, 15)
    if not samples:
        print("No sensor data."); return
    f, s = to_features(samples, smoke_base)
    model = model_bundle["model"]
    sev = int(model.predict([[f, s]])[0])
    proba = model.predict_proba([[f, s]])[0]
    name = model_bundle["labels"][sev]
    print(f"flame_norm={f:.2f} smoke_norm={s:.2f} -> {name}  (confidence {proba.max():.0%})")

    if sev == 0:
        print("No real fire detected - nothing to extinguish.")
    elif sev == 1:
        print("Small fire -> " + ("FAN" if HAS_FAN else "short water burst"))
        if HAS_FAN: link.send("FAN,5000", wait=8)
        else: link.send("A,6000", wait=14)
    else:
        print("Large fire -> water pump with servo sweep")
        link.send("A,30000", wait=40)
    link.send("S")
    print("Mission finished.")


def collect(link, out_csv="truck_data.csv"):
    """Record real truck sensor data with a label you type (0 none,1 small,2 large)."""
    base = read_averaged(link, 10)
    smoke_base = float(np.mean([b[3] for b in base]))
    with open(out_csv, "a", newline="") as fh:
        w = csv.writer(fh)
        if fh.tell() == 0: w.writerow(["flame_norm", "smoke_norm", "label"])
        while True:
            lab = input("Set up the situation, type label 0/1/2 (q = quit): ").strip()
            if lab == "q": break
            if lab not in ("0", "1", "2"): continue
            for _ in range(30):
                v = link.sample()
                if v:
                    f, s = to_features([v], smoke_base); w.writerow([f, s, lab])
                time.sleep(0.1)
            print("  saved 30 samples")


def parse_cell(s):
    r, c = s.split(","); return (int(r), int(c))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port"); ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--start"); ap.add_argument("--fire")
    ap.add_argument("--camera", type=int); ap.add_argument("--collect", action="store_true")
    ap.add_argument("--model", default="fire_model.joblib")
    ap.add_argument("--sim-flame", type=int, default=300, help="simulated flame reading")
    ap.add_argument("--sim-smoke", type=int, default=250, help="simulated smoke reading")
    a = ap.parse_args()

    link = FakeLink(a.sim_flame, a.sim_smoke) if a.simulate else Link(a.port) if a.port else sys.exit("Use --port COMx or --simulate")
    if a.collect:
        collect(link); sys.exit()

    import joblib
    bundle = joblib.load(a.model)
    cap, start, fire = None, None, None
    if a.camera is not None:
        import cv2
        cap = cv2.VideoCapture(a.camera)
        start, fire = camera_locate(cap)
        if not start: sys.exit("Camera locate cancelled")
    else:
        if not (a.start and a.fire): sys.exit("Give --start r,c and --fire r,c (or use --camera)")
        start, fire = parse_cell(a.start), parse_cell(a.fire)
    mission(link, bundle, start, fire, cap)