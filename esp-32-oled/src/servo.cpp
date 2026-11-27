#include "servo.h"

void ServoController::begin()
{
  motor.setPeriodHertz(50);
  servoChannel = motor.attach(SERVO_PIN, 500, 2400);

  if (servoChannel == -1)
  {
    Serial.println("Servo attach failed; motor output disabled");
    return;
  }

  motor.write(NEUTRAL_ANGLE);
  Serial.println("Servo ready on GPIO 18");
}

void ServoController::onExpression(Expression expression)
{
  if (servoChannel == -1)
  {
    return;
  }

  // A small nod acknowledges positive/high-energy reactions.
  if (expression == Expression::Happy ||
      expression == Expression::Excited)
  {
    motor.write(NOD_ANGLE);
    nodActive = true;
    returnAt = millis() + NOD_DURATION_MS;
  }
}

void ServoController::update(unsigned long currentTime)
{
  if (servoChannel == -1 || !nodActive)
  {
    return;
  }

  if (static_cast<long>(currentTime - returnAt) >= 0)
  {
    motor.write(NEUTRAL_ANGLE);
    nodActive = false;
  }
}
