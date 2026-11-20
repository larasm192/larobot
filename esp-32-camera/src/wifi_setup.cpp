#include "wifi_setup.h"
#include <Arduino.h>
#include <WiFi.h>
#include "esp_wifi.h"

// Wi-Fi credentials
static const char* ssid = "VM6822625";
static const char* password = "W7psppuAthhy5fpb";

// ---- Static IP configuration ----
static IPAddress local_IP(192, 168, 0, 62);   // fixed IP for camera
static IPAddress gateway(192, 168, 0, 1);     // router's IP 
static IPAddress subnet(255, 255, 255, 0);
static IPAddress primaryDNS(192, 168, 0, 1);  
static IPAddress secondaryDNS(0, 0, 0, 0);

void connectWiFi() {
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
    
    WiFi.setSleep(false);
    esp_wifi_set_ps(WIFI_PS_NONE);

    Serial.println("\nWi-Fi connected!");
    Serial.print("Camera IP: ");
    Serial.println(WiFi.localIP());
    Serial.printf("WiFi RSSI: %d dBm\n", WiFi.RSSI());
}
