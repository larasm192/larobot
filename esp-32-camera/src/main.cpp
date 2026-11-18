#include <Arduino.h>
#include <WiFi.h>
#include "esp_camera.h"
#include "esp_wifi.h"

// Wi-Fi credentials
const char* ssid = "VM6822625";
const char* password = "W7psppuAthhy5fpb";

// ---- Static IP configuration ----
// Pick an address outside your router's DHCP range so it never gets
// handed out to another device. Adjust these to match your network.
IPAddress local_IP(192, 168, 0, 62);   // the fixed IP you want the camera to use
IPAddress gateway(192, 168, 0, 1);     // your router's IP (usually ends in .1)
IPAddress subnet(255, 255, 255, 0);
IPAddress primaryDNS(192, 168, 0, 1);  // can just match the gateway
IPAddress secondaryDNS(0, 0, 0, 0);

void startCameraServer();

// GOOUUU ESP32-S3-CAM pin configuration (matches CAMERA_MODEL_ESP32S3_EYE)
#define PWDN_GPIO_NUM     -1   // not used on this board
#define RESET_GPIO_NUM    -1   // not used on this board
#define XCLK_GPIO_NUM     15
#define SIOD_GPIO_NUM      4
#define SIOC_GPIO_NUM       5

#define Y9_GPIO_NUM       16
#define Y8_GPIO_NUM       17
#define Y7_GPIO_NUM       18
#define Y6_GPIO_NUM       12
#define Y5_GPIO_NUM       10
#define Y4_GPIO_NUM        8
#define Y3_GPIO_NUM        9
#define Y2_GPIO_NUM       11

#define VSYNC_GPIO_NUM     6
#define HREF_GPIO_NUM      7
#define PCLK_GPIO_NUM     13

void setup() {
    Serial.begin(115200);

    camera_config_t config = {};

    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;

    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;

    config.pin_xclk = XCLK_GPIO_NUM;
    config.pin_pclk = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM;

    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;

    config.pin_pwdn = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;

    config.xclk_freq_hz = 24000000;
    config.pixel_format = PIXFORMAT_JPEG;

    // Camera performance settings
    config.frame_size = FRAMESIZE_QVGA;
    config.jpeg_quality = 25;
    config.fb_count = 3;

    if (psramFound()) {
        config.fb_location = CAMERA_FB_IN_PSRAM;
        config.grab_mode = CAMERA_GRAB_LATEST;
    } else {
        config.fb_count = 1;
        config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    }

    esp_err_t err = esp_camera_init(&config);

    if (err != ESP_OK) {
        Serial.printf("Camera init failed: 0x%x\n", err);
        return;
    }

    Serial.printf("PSRAM found: %d, free: %u\n", psramFound(), ESP.getFreePsram());

    // Apply static IP config BEFORE WiFi.begin()
    if (!WiFi.config(local_IP, gateway, subnet, primaryDNS, secondaryDNS)) {
        Serial.println("Static IP configuration failed!");
    }

    WiFi.begin(ssid, password);
    WiFi.setSleep(false);
    esp_wifi_set_ps(WIFI_PS_NONE);

    Serial.print("Connecting to Wi-Fi");

    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }

    // Disable WiFi power-saving sleep -- critical for low-latency streaming
    WiFi.setSleep(false);

    Serial.println("\nWi-Fi connected!");
    Serial.println("Testing camera capture...");

    camera_fb_t *fb = esp_camera_fb_get();

    if (!fb) {
        Serial.println("Camera capture FAILED!");
    } else {
        Serial.printf(
            "Camera capture OK! Size: %u bytes, Width: %u, Height: %u\n",
            fb->len,
            fb->width,
            fb->height
        );

        esp_camera_fb_return(fb);
    }

    Serial.print("Camera IP: ");
    Serial.println(WiFi.localIP());
    Serial.printf("WiFi RSSI: %d dBm\n", WiFi.RSSI());

    startCameraServer();
}

void loop() {
    delay(1000);
}
