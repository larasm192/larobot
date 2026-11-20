#include <Arduino.h>
#include "camera_init.h"
#include "wifi_setup.h"
#include "mic_init.h"

void startCameraServer();

void setup() {
    Serial.begin(115200);

    if (!initCamera()) {
        return;  // error already printed inside initCamera()
    }

    connectWiFi();
    startCameraServer();
    setupMic();
}

void loop() {
    delay(1000);
}
