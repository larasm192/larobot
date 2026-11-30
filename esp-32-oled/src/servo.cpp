
#include "servo.h"
#include <math.h>

void ServoController::begin()
{
  motor.setPeriodHertz(50);
  servoChannel = motor.attach(SERVO_PIN, 500, 2400);

  if (servoChannel == -1)
  {
    Serial.println("Servo attach failed; motor output disabled");
    return;
  }

  motor.write(CENTRE_ANGLE);
  Serial.println("Servo ready on GPIO 18");
}

void ServoController::setBPM(float bpm)
{
  if (servoChannel == -1 || bpm <= 0)
  {
    currentBPM = 0;
    return;
  }

  currentBPM = constrain(bpm, MIN_BPM, MAX_BPM);
}

void ServoController::update(unsigned long currentTime)
{
  if (servoChannel == -1)
  {
    return;
  }

  if (currentBPM <= 0)
  {
    motor.write(CENTRE_ANGLE);
    return;
  }

  if (currentTime - lastUpdate < UPDATE_INTERVAL_MS)
  {
    return;
  }

  lastUpdate = currentTime;

  // One complete sway cycle every two beats
  float cycleDuration = 120000.0f / currentBPM;

  float phase = fmod(
                    currentTime,
                    cycleDuration) /
                cycleDuration;

  // Smooth oscillation between left and right
  float angle = CENTRE_ANGLE +
                SWAY_AMPLITUDE * sin(2.0f * PI * phase);

  motor.write((int)angle);
}
