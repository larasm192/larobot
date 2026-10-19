
#ifndef FACE_H
#define FACE_H

#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>

class Face {
 public:
  explicit Face(Adafruit_SH1106G& display);

  void drawHappyFace();
  void drawFace(bool eyesClosed);

 private:
  Adafruit_SH1106G& display;

  void drawEyes(bool eyesClosed);
  void drawSmile();
};

#endif
