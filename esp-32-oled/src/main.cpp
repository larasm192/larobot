
#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1

void drawHappyFace();

Adafruit_SH1106G display(
    SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET
);

void setup() {
    Serial.begin(115200);
    Wire.begin(21, 22);

    if (!display.begin(0x3C, true)) {
        Serial.println("OLED not found!");
        while (true) {
            delay(1000);
        }
    }

    drawHappyFace();
}

void loop() {
    // Your face stays on screen
}

void drawHappyFace() {
    display.clearDisplay();

    // EYES
    display.fillRoundRect(29, 4, 20, 24, 8, SH110X_WHITE);
    display.fillRoundRect(79, 4, 20, 24, 8, SH110X_WHITE);

    // HAPPY SMILE 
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

    display.display();
}
