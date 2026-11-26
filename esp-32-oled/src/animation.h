
#ifndef ANIMATION_H
#define ANIMATION_H

#include "face.h"

class Animation {
 public:
  explicit Animation(Face& face);

  void begin();
  void update(unsigned long currentTime);
  bool setExpression(Expression expression);

 private:
  Face& face;

  unsigned long nextBlinkTime = 0;
  unsigned long blinkStartTime = 0;
  unsigned long lastUpdateTime = 0;
  unsigned long transitionStartTime = 0;

  bool eyesClosed = false;
  bool transitionActive = false;
  bool lastRenderedEyesClosed = false;
  bool hasRendered = false;
  bool dirty = true;

  void startBlink(unsigned long currentTime);
  void updateBlink(unsigned long currentTime);
  void render(bool eyesAreClosed);
};

#endif
