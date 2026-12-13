#include <Servo.h>
#include <SoftwareSerial.h>

// =====================================================
//  AI RESCUE TRUCK - ARDUINO SIDE (v3, Bluetooth + AI)
//  Your working v2 logic is kept; it is now triggered by
//  commands from the laptop (Python) over HC-05.
//
//  NEW WIRING
//   HC-05 VCC -> 5V        HC-05 GND -> GND
//   HC-05 TX  -> D3        (Arduino reads here)
//   HC-05 RX  -> D4 through a voltage divider (1k from D4, 2k to GND, HC-05 RX at the middle)
//   MQ-2 AO   -> A3        (analog smoke level, needed for the ML model)
//   Optional fan -> D13 through a transistor/relay
//
//  COMMANDS (end each with newline)
//   F,ms  B,ms  L,ms  R,ms   move / turn for ms milliseconds
//   S                        stop everything
//   Q                        reply "D,left,center,right,smoke"
//   A,ms                     auto-fight: aim at flame and spray for at most ms
//   FAN,ms                   run the fan
//  Every command is answered with OK when finished.
// =====================================================

SoftwareSerial bt(3, 4);   // RX, TX

// ================= MOTOR PINS =================
const int ENA = 11, IN1 = 10, IN2 = 9;    // right motors
const int ENB = 6,  IN3 = 8,  IN4 = 7;    // left motors
const bool LEFT_REVERSED  = false;
const bool RIGHT_REVERSED = true;

// ================= SENSORS =================
#define FLAME_LEFT   A0
#define FLAME_CENTER A1
#define FLAME_RIGHT  A2
#define SMOKE_AO     A3
#define FIRE_DETECT  850

// ================= SERVO / RELAY / FAN =================
#define SERVO_PIN 5
#define RELAY_PIN 12
#define FAN_PIN   13
#define RELAY_ON  LOW
#define RELAY_OFF HIGH

// ================= SETTINGS =================
int forwardSpeed = 160;
int turnSpeed    = 255;
const int KICK_PWM = 255;
const int KICK_MS  = 80;
int smallTurn = 200;

const unsigned long TURN_TIMEOUT_MS    = 2500;
const unsigned long FORWARD_TIMEOUT_MS = 3000;

int servoLeft = 50, servoCenter = 90, servoRight = 130;
const int SWEEP_STEP = 5;
const unsigned long SWEEP_DELAY_MS = 10;
const unsigned long SPRAY_HOLD_MS  = 1500;
const unsigned long MAX_SPRAY_MS   = 30000;
const unsigned long GIVE_UP_MS     = 3000;   // auto-fight ends if no flame seen this long

Servo fireServo;

// serial line buffers (USB + Bluetooth)
char btBuf[24];  byte btN = 0;
char usbBuf[24]; byte usbN = 0;

// ================= SETUP =================
void setup() {
  digitalWrite(RELAY_PIN, RELAY_OFF);
  pinMode(RELAY_PIN, OUTPUT);
  pinMode(FAN_PIN, OUTPUT);
  digitalWrite(FAN_PIN, LOW);

  pinMode(ENA, OUTPUT); pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(ENB, OUTPUT); pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT);

  Serial.begin(9600);
  bt.begin(9600);

  fireServo.attach(SERVO_PIN);
  fireServo.write(servoCenter);
  stopCar();
  delay(2000);
  Serial.println("Rescue Truck Ready");
  bt.println("READY");
}

// ================= MAIN LOOP =================
void loop() {
  poll(bt, btBuf, btN);
  poll(Serial, usbBuf, usbN);     // also lets you test from the Serial Monitor
}

void poll(Stream &s, char *buf, byte &n) {
  while (s.available()) {
    char c = s.read();
    if (c == '\n' || c == '\r') {
      if (n > 0) { buf[n] = 0; n = 0; handleCommand(buf, s); }
    } else if (n < 23) {
      buf[n++] = c;
    }
  }
}

void handleCommand(char *line, Stream &out) {
  char *comma = strchr(line, ',');
  long arg = 0;
  if (comma) { *comma = 0; arg = atol(comma + 1); }
  arg = constrain(arg, 0, 60000);

  if      (!strcmp(line, "F"))   { forward();  delay(arg); stopCar(); }
  else if (!strcmp(line, "B"))   { backward(); delay(arg); stopCar(); }
  else if (!strcmp(line, "L"))   { turnLeft(); delay(arg); stopCar(); }
  else if (!strcmp(line, "R"))   { turnRight();delay(arg); stopCar(); }
  else if (!strcmp(line, "S"))   { stopCar(); pumpOff(); digitalWrite(FAN_PIN, LOW); }
  else if (!strcmp(line, "FAN")) { digitalWrite(FAN_PIN, HIGH); delay(arg); digitalWrite(FAN_PIN, LOW); }
  else if (!strcmp(line, "A"))   { autoFight(arg); }
  else if (!strcmp(line, "Q")) {
    out.print("D,");
    out.print(analogRead(FLAME_LEFT));   out.print(",");
    out.print(analogRead(FLAME_CENTER)); out.print(",");
    out.print(analogRead(FLAME_RIGHT));  out.print(",");
    out.println(analogRead(SMOKE_AO));
    return;                      // no OK needed for Q
  }
  else { out.println("ERR"); return; }
  out.println("OK");
  delay(200);
}

// =================================================
// AUTO FIGHT  (your v2 loop, now with a time limit)
// =================================================
void autoFight(unsigned long maxMs) {
  unsigned long t0 = millis(), lastSeen = millis();
  while (millis() - t0 < maxMs) {
    bool L, C, R;
    readFlames(L, C, R);

    if (!L && !C && !R) {
      stopCar(); pumpOff();
      if (millis() - lastSeen > GIVE_UP_MS) break;     // fire is out / nothing to do
      delay(50);
      continue;
    }
    lastSeen = millis();

    if (C) {
      if (L && !R)      { turnLeft();  delay(smallTurn); stopCar(); delay(150); }
      else if (R && !L) { turnRight(); delay(smallTurn); stopCar(); delay(150); }
      unsigned long left = maxMs - (millis() - t0);
      sprayWater(left);
      delay(300);
    }
    else if (L && !R) turnUntilCenter(true);
    else if (R && !L) turnUntilCenter(false);
    else              forwardUntilCenter();
  }
  stopCar(); pumpOff();
}

// =================================================
// SENSOR HELPERS
// =================================================
void readFlames(bool &L, bool &C, bool &R) {
  L = analogRead(FLAME_LEFT)   < FIRE_DETECT;
  C = analogRead(FLAME_CENTER) < FIRE_DETECT;
  R = analogRead(FLAME_RIGHT)  < FIRE_DETECT;
}

bool anyFire() {
  bool L, C, R;
  readFlames(L, C, R);
  return L || C || R;
}

void turnUntilCenter(bool toLeft) {
  unsigned long start = millis();
  if (toLeft) turnLeft(); else turnRight();
  while (millis() - start < TURN_TIMEOUT_MS) {
    bool L, C, R;
    readFlames(L, C, R);
    if (C) break;
    if (toLeft  && !L) break;
    if (!toLeft && !R) break;
    delay(5);
  }
  stopCar();
  delay(200);
}

void forwardUntilCenter() {
  unsigned long start = millis();
  forward();
  while (millis() - start < FORWARD_TIMEOUT_MS) {
    bool L, C, R;
    readFlames(L, C, R);
    if (C) break;
    if (!(L && R)) break;
    delay(5);
  }
  stopCar();
  delay(200);
}

// =================================================
// MOTOR FUNCTIONS
// =================================================
void leftSide(int dir, int speed) {
  if (LEFT_REVERSED) dir = -dir;
  if (dir == 0) { analogWrite(ENB, 0); digitalWrite(IN3, LOW); digitalWrite(IN4, LOW); return; }
  digitalWrite(IN3, dir > 0 ? HIGH : LOW);
  digitalWrite(IN4, dir > 0 ? LOW : HIGH);
  analogWrite(ENB, constrain(speed, 0, 255));
}

void rightSide(int dir, int speed) {
  if (RIGHT_REVERSED) dir = -dir;
  if (dir == 0) { analogWrite(ENA, 0); digitalWrite(IN1, LOW); digitalWrite(IN2, LOW); return; }
  digitalWrite(IN1, dir > 0 ? HIGH : LOW);
  digitalWrite(IN2, dir > 0 ? LOW : HIGH);
  analogWrite(ENA, constrain(speed, 0, 255));
}

void drive(int l, int r, int speed) {
  leftSide(l, KICK_PWM); rightSide(r, KICK_PWM);
  delay(KICK_MS);
  leftSide(l, speed);    rightSide(r, speed);
}

void forward()   { drive( 1,  1, forwardSpeed); }
void backward()  { drive(-1, -1, forwardSpeed); }
void turnLeft()  { drive(-1,  1, turnSpeed); }
void turnRight() { drive( 1, -1, turnSpeed); }

void stopCar() { leftSide(0, 0); rightSide(0, 0); }

// =================================================
// PUMP / SPRAY
// =================================================
void pumpOn()  { digitalWrite(RELAY_PIN, RELAY_ON); }
void pumpOff() { digitalWrite(RELAY_PIN, RELAY_OFF); }

void servoMove(int from, int to) {
  int a = from;
  while (a != to) {
    if (abs(to - a) <= 5) a = to;
    else a += (to > a) ? 5 : -5;
    fireServo.write(a);
    delay(12);
  }
}

void sprayWater(unsigned long limitMs) {
  stopCar();
  if (limitMs > MAX_SPRAY_MS) limitMs = MAX_SPRAY_MS;

  servoMove(servoCenter, servoLeft);
  pumpOn();
  delay(150);

  unsigned long start = millis(), lastFire = millis();
  int pos = servoLeft, dir = 1;

  while (true) {
    unsigned long now = millis();
    if (anyFire()) lastFire = now;
    if (now - lastFire >= SPRAY_HOLD_MS) break;
    if (now - start >= limitMs) break;

    pos += dir * SWEEP_STEP;
    if (pos >= servoRight) { pos = servoRight; dir = -1; }
    if (pos <= servoLeft)  { pos = servoLeft;  dir =  1; }
    fireServo.write(pos);
    delay(SWEEP_DELAY_MS);
  }

  pumpOff();
  servoMove(pos, servoCenter);
  delay(500);
}
