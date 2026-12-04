
#ifndef SERVO_H
#define SERVO_H

#include <Arduino.h>
#include <ESP32Servo.h>

class ServoController
{
public:
  void begin();
  void setBPM(float bpm);
  void triggerWave();
  void update(unsigned long currentTime);

private:
  static constexpr int SERVO_PIN = 18;
  static constexpr int CENTRE_ANGLE = 90;
  static constexpr int SWAY_AMPLITUDE = 20;
  static constexpr int WAVE_AMPLITUDE = 30;

  static constexpr float MIN_BPM = 50.0f;
  static constexpr float MAX_BPM = 180.0f;

  static constexpr unsigned long UPDATE_INTERVAL_MS = 20;
  static constexpr unsigned long WAVE_PERIOD_MS = 600;
  static constexpr int WAVE_CYCLES = 3;

  Servo motor;
  int servoChannel = -1;

  float currentBPM = 0.0f;
  unsigned long lastUpdate = 0;

  bool waveActive = false;
  unsigned long waveStartTime = 0;
};

#endif
