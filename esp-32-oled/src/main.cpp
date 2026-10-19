
#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>
#include <Arduino.h>
#include <Wire.h>

#include "animation.h"
#include "face.h"

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1

Adafruit_SH1106G display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

Face face(display);
Animation animation(face);

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);

  if (!display.begin(0x3C, true)) {
    Serial.println("OLED not found!");

    while (true) {
      delay(1000);
    }
  }

  randomSeed(micros());
  animation.begin();
}

void loop() { animation.update(millis()); }
