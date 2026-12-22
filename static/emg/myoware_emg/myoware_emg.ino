// MyoWare 2.0 -> ELEGOO Uno R3 EMG streamer
// Streams one line per sample: "t_ms,env,raw\n" at 115200 baud.
//
// Wiring (MyoWare 2.0 Arduino Shield or Link Shield / cable):
//   ENV output -> A0
//   RAW output -> A1   (optional; set SEND_RAW to 0 if not wired)
//   GND        -> GND
//
// 500 Hz keeps each line (~18 bytes) well inside the ~11.5 kB/s that
// 115200 baud can carry, so samples are never delayed by a full TX buffer.

const uint8_t ENV_PIN = A0;
const uint8_t RAW_PIN = A1;
#define SEND_RAW 1

const unsigned long SAMPLE_RATE_HZ = 500;
const unsigned long PERIOD_US = 1000000UL / SAMPLE_RATE_HZ;

unsigned long nextSampleUs;

void setup() {
  Serial.begin(115200);
  // Lines starting with '#' are shown in the website's log, not plotted.
  Serial.println(F("# MyoWare EMG stream"));
#if SEND_RAW
  Serial.println(F("# format: t_ms,env,raw @ 500 Hz"));
#else
  Serial.println(F("# format: t_ms,env @ 500 Hz"));
#endif
  nextSampleUs = micros();
}

void loop() {
  unsigned long now = micros();
  if ((long)(now - nextSampleUs) < 0) return;
  nextSampleUs += PERIOD_US;

  int env = analogRead(ENV_PIN);
  Serial.print(now / 1000UL);
  Serial.print(',');
  Serial.print(env);
#if SEND_RAW
  int raw = analogRead(RAW_PIN);
  Serial.print(',');
  Serial.print(raw);
#endif
  Serial.print('\n');
}
