#pragma once

// Applies static IP config, connects to WiFi, and disables power-save
// mode (both at the Arduino layer and the underlying esp-idf driver --
// this combination was needed to eliminate multi-hundred-ms transmit
// stalls during streaming). Blocks until connected.
void connectWiFi();
