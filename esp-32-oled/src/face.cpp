#include "face.h"
#include <Arduino.h>
#include <math.h>

namespace
{
  constexpr uint16_t ON = SH110X_WHITE;
  constexpr uint16_t OFF = SH110X_BLACK;

  constexpr int LEFT_CX = 38;  // left eye centre x
  constexpr int RIGHT_CX = 90; // right eye centre x
  constexpr int MID_X = 64;    // face centre line

  // Line with thickness (offsets vertically for shallow lines, horizontally for steep ones)
  void thickLine(Adafruit_SH1106G &d, int x0, int y0, int x1, int y1, int th)
  {
    bool shallow = abs(x1 - x0) >= abs(y1 - y0);
    for (int i = 0; i < th; i++)
    {
      if (shallow)
        d.drawLine(x0, y0 + i, x1, y1 + i, ON);
      else
        d.drawLine(x0 + i, y0, x1 + i, y1, ON);
    }
  }

  // Arc in screen coords (0deg = right, 90deg = down, 270deg = up). Angles in multiples of 10.
  void arc(Adafruit_SH1106G &d, int cx, int cy, int r, int a0, int a1, int th)
  {
    const float k = PI / 180.0f;
    int px = (int)round(cx + r * cos(a0 * k));
    int py = (int)round(cy + r * sin(a0 * k));
    for (int a = a0 + 10; a <= a1; a += 10)
    {
      int x = (int)round(cx + r * cos(a * k));
      int y = (int)round(cy + r * sin(a * k));
      thickLine(d, px, py, x, y, th);
      px = x;
      py = y;
    }
  }

  // Open smiling mouth: white rim, dark inside, little tongue
  void openMouth(Adafruit_SH1106G &d, int cx, int top, int r)
  {
    for (int dy = 0; dy <= r; dy++)
    {
      int w = (int)sqrt((float)(r * r - dy * dy));
      d.drawFastHLine(cx - w, top + dy, 2 * w + 1, ON);
    }

    int ri = r - 2;
    for (int dy = 2; dy <= ri; dy++)
    {
      int w = (int)sqrt((float)(ri * ri - dy * dy));
      d.drawFastHLine(cx - w, top + dy, 2 * w + 1, OFF);
    }

    int base = ri - 2;
    for (int k = 0; k < 5; k++)
    {
      int dy = base - k;
      if (dy < 3)
        break;
      int iw = (int)sqrt((float)(ri * ri - dy * dy)) - 1;
      int tw = (int)round(6.0f * sqrt(1.0f - (k * k) / 25.0f));
      int w = min(tw, iw);
      if (w > 0)
        d.drawFastHLine(cx - w, top + dy, 2 * w + 1, ON);
    }
  }

  void sparkle(Adafruit_SH1106G &d, int x, int y, int s)
  {
    d.drawFastHLine(x - s, y, 2 * s + 1, ON);
    d.drawFastVLine(x, y - s, 2 * s + 1, ON);
    if (s >= 3)
    {
      d.drawPixel(x - 1, y - 1, ON);
      d.drawPixel(x + 1, y - 1, ON);
      d.drawPixel(x - 1, y + 1, ON);
      d.drawPixel(x + 1, y + 1, ON);
    }
  }

  void tear(Adafruit_SH1106G &d, int x, int y)
  {
    d.fillTriangle(x, y - 4, x - 2, y, x + 2, y, ON);
    d.fillCircle(x, y + 1, 2, ON);
  }
} // namespace

Face::Face(Adafruit_SH1106G &display) : display(display) {}

bool Face::setExpression(Expression nextExpression)
{
  if (expression == nextExpression)
  {
    return false;
  }

  expression = nextExpression;
  return true;
}

Expression Face::getExpression() const
{
  return expression;
}

void Face::drawHappyFace()
{
  setExpression(Expression::Happy);
  drawFace(false);
}

// Main rendering function
void Face::drawFace(bool eyesClosed)
{
  display.clearDisplay();
  drawEyes(eyesClosed);
  drawMouth();
  display.display();
}

// Eye rendering
void Face::drawEyes(bool eyesClosed)
{
  const float t = millis() / 1000.0f;

  // Gentle eye movement
  const int gazeX = (int)round(sin(t * 0.65f) * 2.0f);
  const int gazeY = (int)round(sin(t * 0.4f) * 1.0f);

  for (int side = 0; side < 2; side++)
  {
    const int cx = side ? RIGHT_CX : LEFT_CX;
    const int out = side ? 1 : -1; // direction pointing away from face centre
    const int x = cx - 11;         // left edge of a 22px wide eye

    if (eyesClosed)
    {
      // Relaxed closed eye: soft downward curve
      arc(display, cx, 25, 10, 40, 140, 3);
      continue;
    }

    switch (expression)
    {

    case Expression::Listening:
    {
      // Round attentive eyes, tracking pupils with a little shine
      display.fillRoundRect(x, 17, 22, 23, 8, ON);
      display.fillCircle(cx + gazeX, 29 + gazeY, 5, OFF);
      display.fillCircle(cx + gazeX - 1, 27 + gazeY, 1, ON);
      break;
    }

    case Expression::Happy:
    {
      // ^ ^ eyes (upward arcs)
      arc(display, cx, 36, 12, 200, 340, 3);

      // Blush hatching on the outer cheeks
      int chx = cx + out * 17;
      for (int k = -1; k <= 1; k++)
      {
        display.drawLine(chx + k * 4 - 1, 46, chx + k * 4 + 1, 43, ON);
      }
      break;
    }

    case Expression::Sad:
    {
      // Round eye with the outer top corner cut away -> droopy, pleading look
      display.fillRoundRect(x, 17, 22, 23, 8, ON);
      display.fillTriangle(cx + out * 12, 14,
                           cx - out * 12, 14,
                           cx + out * 12, 25, OFF);

      // Big glossy pupil, looking down
      display.fillCircle(cx + gazeX / 2, 32, 4, OFF);
      display.fillCircle(cx + gazeX / 2 - 1, 30, 1, ON);
      break;
    }

    case Expression::Angry:
    {
      // Eye with inner top cut away -> slanted lid
      display.fillRoundRect(x, 17, 22, 23, 8, ON);
      display.fillTriangle(cx + out * 12, 14,
                           cx - out * 12, 14,
                           cx - out * 12, 26, OFF);

      // Pupil pushed up and inward against the lid
      display.fillCircle(cx - out * 2, 28, 4, OFF);

      // Heavy brow, parallel to the lid with a dark gap
      thickLine(display, cx + out * 12, 8, cx - out * 12, 20, 3);
      break;
    }

    case Expression::Concerned:
    {
      // Tall eyes, big pupils, brows raised at the inner ends
      display.fillRoundRect(cx - 10, 15, 20, 26, 9, ON);
      display.fillCircle(cx + gazeX, 31 + gazeY, 4, OFF);
      display.fillCircle(cx + gazeX - 1, 29 + gazeY, 1, ON);

      thickLine(display, cx + out * 11, 10, cx - out * 8, 4, 2);
      break;
    }

    case Expression::Surprised:
    {
      // Very wide eyes with tiny pupils
      display.fillRoundRect(cx - 11, 13, 22, 30, 11, ON);
      display.fillCircle(cx, 28, 3, OFF);
      display.drawPixel(cx - 1, 27, ON);

      // High arched brows
      arc(display, cx, 16, 12, 220, 320, 2);
      break;
    }

    case Expression::Displeased:
    {
      // Flat half-lidded eyes with a lid bar, glancing sideways
      display.fillRoundRect(x, 22, 22, 17, 6, ON);
      display.fillRect(x, 22, 22, 6, OFF);
      display.fillRect(x - 1, 24, 24, 2, ON); // lid
      display.fillCircle(cx + 4, 33, 3, OFF);
      break;
    }

    case Expression::Excited:
    {
      // Huge starry eyes
      display.fillRoundRect(cx - 11, 13, 22, 29, 10, ON);
      display.fillCircle(cx, 28, 6, OFF);
      display.fillCircle(cx - 3, 25, 2, ON);
      display.fillCircle(cx + 3, 31, 1, ON);
      break;
    }
    }
  }

  if (eyesClosed)
  {
    return;
  }

  // Extra decorations that aren't per-eye
  switch (expression)
  {
  case Expression::Sad:
  {
    // Slowly falling tear from the left eye
    int ty = 42 + (int)(fmod(t, 2.5f) / 2.5f * 12.0f);
    tear(display, LEFT_CX - 7, ty);
    break;
  }

  case Expression::Concerned:
  {
    // Sweat drop
    int by = 10 + (int)(fmod(t, 1.5f) / 1.5f * 4.0f);
    display.fillTriangle(113, by - 4, 111, by, 115, by, ON);
    display.fillCircle(113, by + 1, 2, ON);
    break;
  }

  case Expression::Excited:
  {
    // Twinkling sparkles at the sides
    sparkle(display, 12, 14, 2 + (int)(fabs(sin(t * 4.0f)) * 3.0f));
    sparkle(display, 116, 20, 2 + (int)(fabs(sin(t * 4.0f + 1.5f)) * 3.0f));
    break;
  }

  default:
    break;
  }
}

// Mouth rendering
void Face::drawMouth()
{
  const float t = millis() / 1000.0f;

  switch (expression)
  {

  case Expression::Listening:
    // Small neutral mouth that gently "breathes"
    if (sin(t * 1.5f) > 0.7f)
    {
      display.drawLine(57, 49, 71, 49, SH110X_WHITE);
    }
    else
    {
      display.drawLine(57, 50, 71, 50, SH110X_WHITE);
    }
    break;

  case Expression::Happy:
    drawSmile(false);
    break;

  case Expression::Sad:
    drawFrown();
    break;

  case Expression::Concerned:
  {
    // Wobbly, nervous mouth
    thickLine(display, 52, 50, 58, 46, 2);
    thickLine(display, 58, 46, 64, 50, 2);
    thickLine(display, 64, 50, 70, 46, 2);
    thickLine(display, 70, 46, 76, 50, 2);
    break;
  }

  case Expression::Angry:
  {
    // Gritted teeth
    display.drawRoundRect(50, 46, 28, 11, 3, ON);
    display.drawFastHLine(51, 51, 26, ON);
    display.drawFastVLine(57, 47, 9, ON);
    display.drawFastVLine(64, 47, 9, ON);
    display.drawFastVLine(71, 47, 9, ON);
    break;
  }

  case Expression::Surprised:
    // Open "O"
    display.fillRoundRect(58, 44, 12, 14, 6, ON);
    display.fillRoundRect(60, 46, 8, 10, 4, OFF);
    break;

  case Expression::Displeased:
  {
    // Flat, disapproving line with turned-down corners
    thickLine(display, 53, 48, 57, 51, 2);
    thickLine(display, 57, 51, 71, 51, 2);
    thickLine(display, 71, 51, 75, 48, 2);
    break;
  }

  case Expression::Excited:
  {
    // Open smile that gently pulses
    int r = 12 + (int)round(sin(t * 3.0f));
    openMouth(display, MID_X, 43, r);
    break;
  }
  }
}

void Face::drawSmile(bool open)
{
  if (open)
  {
    openMouth(display, MID_X, 43, 12);
    return;
  }

  // Wide, soft smile
  arc(display, MID_X, 40, 14, 30, 150, 2);
}

void Face::drawFrown()
{
  // Small, low frown
  arc(display, MID_X, 57, 12, 220, 320, 2);
}