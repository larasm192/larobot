
#ifndef ANIMATION_H
#define ANIMATION_H

#include "face.h"

class Animation {
 public:
  explicit Animation(Face& face);

  void begin();
  void update(unsigned long currentTime);

 private:
  Face& face;

  unsigned long nextBlinkTime = 0;
  unsigned long blinkStartTime = 0;

  bool eyesClosed = false;

  void startBlink(unsigned long currentTime);
  void updateBlink(unsigned long currentTime);
};

#endif
