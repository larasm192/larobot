#pragma once

// Initializes the INMP441 I2S microphone and starts its reader on a
// dedicated FreeRTOS task (pinned to core 1) so audio reads never block
// on, or get starved by, WiFi/camera activity on core 0.
void setupMic();
