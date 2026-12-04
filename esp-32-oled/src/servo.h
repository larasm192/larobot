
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
  void startDance();
  void stopMovement();
  void update(unsigned long currentTime);

private:
  enum class Mode
  {
    Idle,
    Waving,
    Dancing
  };

  static constexpr int SERVO_1_PIN = 18;
  static constexpr int SERVO_2_PIN = 19;
  static constexpr int SERVO_1_NEUTRAL_ANGLE = 90;
  static constexpr int SERVO_2_NEUTRAL_ANGLE = 90;
  static constexpr int MIN_SAFE_ANGLE = 45;
  static constexpr int MAX_SAFE_ANGLE = 135;
  static constexpr int WAVE_AMPLITUDE = 30;
  static constexpr int DANCE_AMPLITUDE = 20;
  static constexpr float MIN_BPM = 50.0f;
  static constexpr float MAX_BPM = 180.0f;

  static constexpr unsigned long UPDATE_INTERVAL_MS = 20;
  static constexpr unsigned long WAVE_PERIOD_MS = 600;
  static constexpr int WAVE_CYCLES = 3;
  static constexpr unsigned long DANCE_PERIOD_MS = 1200;

  static constexpr int SERVO_COUNT = 2;

  void beginMovement(Mode nextMode, unsigned long currentTime);
  void writeNeutral();
  void writeAngle(int servoIndex, int angle);
  void writeAngles(int offset);

  Servo motors[SERVO_COUNT];
  int servoPins[SERVO_COUNT] = {SERVO_1_PIN, SERVO_2_PIN};
  int neutralAngles[SERVO_COUNT] = {
      SERVO_1_NEUTRAL_ANGLE,
      SERVO_2_NEUTRAL_ANGLE};
  int lastWrittenAngles[SERVO_COUNT] = {-1, -1};

  float currentBPM = 0.0f;
  Mode mode = Mode::Idle;
  unsigned long modeStartTime = 0;
  unsigned long lastUpdateTime = 0;
};

#endif
