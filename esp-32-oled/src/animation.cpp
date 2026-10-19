
#include "animation.h"

Animation::Animation(Face& face) : face(face) {}

void Animation::begin() {
  unsigned long now = millis();

  nextBlinkTime = now + 2000;

  face.drawHappyFace();
}

void Animation::update(unsigned long currentTime) {
  if (!eyesClosed && currentTime >= nextBlinkTime) {
    startBlink(currentTime);
  }

  updateBlink(currentTime);

  face.drawFace(eyesClosed);
}

void Animation::startBlink(unsigned long currentTime) {
  eyesClosed = true;
  blinkStartTime = currentTime;
  nextBlinkTime = currentTime + random(1000, 6000);
}

void Animation::updateBlink(unsigned long currentTime) {
  if (eyesClosed && currentTime - blinkStartTime >= 150) {
    eyesClosed = false;
  }
}
