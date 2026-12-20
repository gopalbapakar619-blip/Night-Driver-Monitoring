/*
 * Night Driver Monitoring System - Optional Arduino Alert Hardware Sketch
 * Hardware:
 *   - Red LED (+ 220 ohm resistor) on Pin 8
 *   - Yellow LED (+ 220 ohm resistor) on Pin 9 (optional)
 *   - Active Piezo Buzzer on Pin 10
 *
 * Serial protocol (9600 baud, single ASCII byte from Python backend):
 *   '0' -> Alert / Safe (all off)
 *   '1' -> Caution (yellow LED on, brief double chirp)
 *   '2' -> Drowsy Warning (red LED flashing, continuous pulsing beep)
 *   '3' -> Emergency Warning (rapid strobe red LED + urgent alarm tone)
 */

const int RED_LED_PIN = 8;
const int YELLOW_LED_PIN = 9;
const int BUZZER_PIN = 10;

char currentState = '0';
unsigned long lastToggle = 0;
bool pulseOn = false;

void setup() {
  pinMode(RED_LED_PIN, OUTPUT);
  pinMode(YELLOW_LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(RED_LED_PIN, LOW);
  digitalWrite(YELLOW_LED_PIN, LOW);
  noTone(BUZZER_PIN);
  Serial.begin(9600);
}

void loop() {
  while (Serial.available() > 0) {
    char incoming = Serial.read();
    if (incoming == '0' || incoming == '1' || incoming == '2' || incoming == '3') {
      currentState = incoming;
      lastToggle = millis();
      pulseOn = true;
    }
  }

  unsigned long now = millis();

  if (currentState == '0') {
    digitalWrite(RED_LED_PIN, LOW);
    digitalWrite(YELLOW_LED_PIN, LOW);
    noTone(BUZZER_PIN);
  } else if (currentState == '1') {
    digitalWrite(RED_LED_PIN, LOW);
    digitalWrite(YELLOW_LED_PIN, HIGH);
    noTone(BUZZER_PIN);
  } else if (currentState == '2') {
    digitalWrite(YELLOW_LED_PIN, LOW);
    if (now - lastToggle >= 220) {
      lastToggle = now;
      pulseOn = !pulseOn;
    }
    digitalWrite(RED_LED_PIN, pulseOn ? HIGH : LOW);
    if (pulseOn) {
      tone(BUZZER_PIN, 1200);
    } else {
      noTone(BUZZER_PIN);
    }
  } else if (currentState == '3') {
    digitalWrite(YELLOW_LED_PIN, LOW);
    if (now - lastToggle >= 95) {
      lastToggle = now;
      pulseOn = !pulseOn;
    }
    digitalWrite(RED_LED_PIN, pulseOn ? HIGH : LOW);
    tone(BUZZER_PIN, pulseOn ? 1850 : 1250);
  }
}
