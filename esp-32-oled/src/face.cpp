
#include "face.h"

Face::Face(Adafruit_SH1106G& display) : display(display) {}

void Face::drawHappyFace() { drawFace(false); }

void Face::drawFace(bool eyesClosed) {
  display.clearDisplay();

  drawEyes(eyesClosed);
  drawSmile();

  display.display();
}

void Face::drawEyes(bool eyesClosed) {
  int leftX = 29;
  int rightX = 79;
  int eyeY = 4;

  if (eyesClosed) {
    // Closed eyes
    display.drawLine(leftX, eyeY + 12, leftX + 20, eyeY + 12, SH110X_WHITE);
    display.drawLine(rightX, eyeY + 12, rightX + 20, eyeY + 12, SH110X_WHITE);
  } else {
    // Open eyes
    display.fillRoundRect(leftX, eyeY, 20, 24, 8, SH110X_WHITE);
    display.fillRoundRect(rightX, eyeY, 20, 24, 8, SH110X_WHITE);
  }
}

void Face::drawSmile() {
  display.drawLine(48, 45, 53, 50, SH110X_WHITE);
  display.drawLine(53, 50, 58, 53, SH110X_WHITE);
  display.drawLine(58, 53, 64, 54, SH110X_WHITE);
  display.drawLine(64, 54, 70, 53, SH110X_WHITE);
  display.drawLine(70, 53, 75, 50, SH110X_WHITE);
  display.drawLine(75, 50, 80, 45, SH110X_WHITE);

  // Add thickness
  display.drawLine(48, 46, 53, 51, SH110X_WHITE);
  display.drawLine(53, 51, 58, 54, SH110X_WHITE);
  display.drawLine(58, 54, 64, 55, SH110X_WHITE);
  display.drawLine(64, 55, 70, 54, SH110X_WHITE);
  display.drawLine(70, 54, 75, 51, SH110X_WHITE);
  display.drawLine(75, 51, 80, 46, SH110X_WHITE);
}
