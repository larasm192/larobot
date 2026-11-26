
#include "animation.h"

Animation::Animation(Face& face) : face(face) {}

void Animation::begin() {
  lastUpdateTime = millis();
  nextBlinkTime = lastUpdateTime + 2000;
  eyesClosed = false;
  transitionActive = false;
  dirty = true;
  render(false);
}

void Animation::update(unsigned long currentTime) {
  lastUpdateTime = currentTime;

  if (!eyesClosed &&
      static_cast<long>(currentTime - nextBlinkTime) >= 0) {
    startBlink(currentTime);
  }

  updateBlink(currentTime);

  const unsigned long transitionElapsed =
      currentTime - transitionStartTime;
  const bool transitionEyesClosed =
      transitionActive && transitionElapsed < 60;
  if (transitionActive && transitionElapsed >= 120) {
    transitionActive = false;
  }

  render(eyesClosed || transitionEyesClosed);
}

bool Animation::setExpression(Expression expression) {
  if (!face.setExpression(expression)) {
    return false;
  }

  transitionStartTime = lastUpdateTime;
  transitionActive = true;
  dirty = true;
  return true;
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

void Animation::render(bool eyesAreClosed) {
  if (!dirty && hasRendered &&
      eyesAreClosed == lastRenderedEyesClosed) {
    return;
  }

  face.drawFace(eyesAreClosed);
  lastRenderedEyesClosed = eyesAreClosed;
  hasRendered = true;
  dirty = false;
}
