#include <ESP32Servo.h>

const int PAN_PIN = 18;
const int TILT_PIN = 19;
const int LASER_PIN = 25;
const int MIN_PULSE = 500;
const int MAX_PULSE = 2400;
const int START_ANGLE = 90;

Servo pan;
Servo tilt;

void setup() {
  pinMode(LASER_PIN, OUTPUT);
  digitalWrite(LASER_PIN, LOW);
  Serial.begin(115200);

  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  pan.setPeriodHertz(50);
  tilt.setPeriodHertz(50);

  pan.attach(PAN_PIN, MIN_PULSE, MAX_PULSE);
  pan.write(START_ANGLE);
  delay(500);
  tilt.attach(TILT_PIN, MIN_PULSE, MAX_PULSE);
  tilt.write(START_ANGLE);

  Serial.println("Ready. Type p 90, t 90, l 1 or l 0");
}

void loop() {
  if (Serial.available() == 0) {
    return;
  }
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() < 3) {
    return;
  }

  char command = line.charAt(0);
  int value = line.substring(2).toInt();

  if (command == 'p') {
    value = constrain(value, 0, 180);
    pan.write(value);
    Serial.printf("pan %d\n", value);
  } else if (command == 't') {
    value = constrain(value, 0, 180);
    tilt.write(value);
    Serial.printf("tilt %d\n", value);
  } else if (command == 'l') {
    if (value == 1) {
      digitalWrite(LASER_PIN, HIGH);
      Serial.println("laser on");
    } else {
      digitalWrite(LASER_PIN, LOW);
      Serial.println("laser off");
    }
  } else {
    Serial.println("Commands: p <angle>, t <angle>, l 1, l 0");
  }
}