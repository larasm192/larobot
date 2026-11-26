
#ifndef FACE_H
#define FACE_H

#include <stdint.h>

#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>

enum class Expression : uint8_t {
  Listening,
  Happy,
  Sad,
  Angry,
  Concerned,
  Surprised,
  Displeased,
  Excited,
};

class Face {
 public:
  explicit Face(Adafruit_SH1106G& display);

  bool setExpression(Expression expression);
  Expression getExpression() const;

  void drawHappyFace();
  void drawFace(bool eyesClosed);

 private:
  Adafruit_SH1106G& display;
  Expression expression = Expression::Listening;

  void drawEyes(bool eyesClosed);
  void drawMouth();
  void drawSmile(bool open);
  void drawFrown();
};

#endif
