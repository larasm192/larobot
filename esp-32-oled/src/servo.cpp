
#include "servo.h"
#include <math.h>

void ServoController::begin()
{
  bool allServosAttached = true;

  for (int index = 0; index < SERVO_COUNT; ++index)
  {
    motors[index].setPeriodHertz(50);
    motors[index].attach(servoPins[index], 500, 2400);

    if (!motors[index].attached())
    {
      allServosAttached = false;
      Serial.print("Servo attach failed on GPIO ");
      Serial.println(servoPins[index]);
      continue;
    }

    writeAngle(index, neutralAngles[index]);
  }

  if (allServosAttached)
  {
    Serial.println("Both servos ready on GPIO 18 and GPIO 19");
  }
}

void ServoController::triggerWave()
{
  beginMovement(Mode::Waving, millis());
  Serial.println("Servo wave triggered!");
}

void ServoController::startDance()
{
  beginMovement(Mode::Dancing, millis());
  Serial.println("Servo dance started");
}

void ServoController::stopMovement()
{
  mode = Mode::Idle;
  writeNeutral();
  Serial.println("Servo movement stopped");
}

void ServoController::beginMovement(Mode nextMode, unsigned long currentTime)
{
  writeNeutral();
  mode = nextMode;
  modeStartTime = currentTime;
  lastUpdateTime = currentTime - UPDATE_INTERVAL_MS;
}

void ServoController::update(unsigned long currentTime)
{
  if (currentTime - lastUpdateTime < UPDATE_INTERVAL_MS)
  {
    return;
  }

  lastUpdateTime = currentTime;

  if (mode == Mode::Idle)
  {
    return;
  }

  unsigned long period = mode == Mode::Waving
                             ? WAVE_PERIOD_MS
                             : DANCE_PERIOD_MS;
  unsigned long elapsed = currentTime - modeStartTime;

  if (mode == Mode::Waving &&
      elapsed >= WAVE_PERIOD_MS * WAVE_CYCLES)
  {
    mode = Mode::Idle;
    writeNeutral();
    Serial.println("Servo wave finished");
    return;
  }

  const int amplitude = mode == Mode::Waving
                            ? WAVE_AMPLITUDE
                            : DANCE_AMPLITUDE;
  const float phase = static_cast<float>(elapsed % period) / period;
  const int offset = static_cast<int>(
      lroundf(amplitude * sinf(2.0f * PI * phase)));
  if (mode == Mode::Waving)
  {
    for (int index = 0; index < SERVO_COUNT; ++index)
    {
      const int angle = index == WAVE_SERVO_INDEX
                            ? neutralAngles[index] + offset
                            : neutralAngles[index];
      writeAngle(index, angle);
    }
  }
  else
  {
    writeAngles(offset);
  }
}

void ServoController::writeNeutral()
{
  for (int index = 0; index < SERVO_COUNT; ++index)
  {
    writeAngle(index, neutralAngles[index]);
  }
}

void ServoController::writeAngles(int offset)
{
  for (int index = 0; index < SERVO_COUNT; ++index)
  {
    writeAngle(index, neutralAngles[index] + offset);
  }
}

void ServoController::writeAngle(int servoIndex, int angle)
{
  if (!motors[servoIndex].attached())
  {
    return;
  }

  const int safeAngle = constrain(angle, MIN_SAFE_ANGLE, MAX_SAFE_ANGLE);
  if (safeAngle == lastWrittenAngles[servoIndex])
  {
    return;
  }

  motors[servoIndex].write(safeAngle);
  lastWrittenAngles[servoIndex] = safeAngle;
}
