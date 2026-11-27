#ifndef SERVO_H
#define SERVO_H

#include <Arduino.h>
#include <ESP32Servo.h>

#include "face.h"

class ServoController
{
public:
  void begin();
  void onExpression(Expression expression);
  void update(unsigned long currentTime);

private:
  static constexpr int SERVO_PIN = 18;
  static constexpr int NEUTRAL_ANGLE = 90;
  static constexpr int NOD_ANGLE = 65;
  static constexpr unsigned long NOD_DURATION_MS = 180;

  Servo motor;
  int servoChannel = -1;
  bool nodActive = false;
  unsigned long returnAt = 0;
};

#endif
