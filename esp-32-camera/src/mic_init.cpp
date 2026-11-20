#include "mic_init.h"
#include <Arduino.h>
#include <driver/i2s.h>

#define I2S_SCK   42   // BCLK
#define I2S_WS    40   // LRCLK / WS
#define I2S_SD    41   // DOUT from mic

#define I2S_PORT        I2S_NUM_0
#define I2S_SAMPLE_RATE 16000
#define I2S_BUFFER_LEN  512

static int32_t micBuffer[I2S_BUFFER_LEN];

// test to remove
static void micTask(void *pvParameters) {
    size_t bytes_read = 0;

    while (true) {
        i2s_read(I2S_PORT, micBuffer, sizeof(micBuffer), &bytes_read, portMAX_DELAY);

        int samples_read = bytes_read / sizeof(int32_t);
        if (samples_read <= 0) {
            continue;
        }

        double sum = 0;
        for (int i = 0; i < samples_read; i++) {
            // INMP441 sends 24-bit audio left-aligned in a 32-bit I2S word
            int32_t sample = micBuffer[i] >> 8;
            sum += (double)sample * sample;
        }

        double rms = sqrt(sum / samples_read);
        Serial.printf("Mic RMS: %.2f\n", rms);
        delay(100);  // don't spam the serial output too much
    }
}

void setupMic() {
    i2s_config_t i2s_config = {
        .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
        .sample_rate = I2S_SAMPLE_RATE,
        .bits_per_sample = I2S_BITS_PER_SAMPLE_32BIT,
        .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,   // L/R pin tied to GND
        .communication_format = I2S_COMM_FORMAT_STAND_I2S,
        .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
        .dma_buf_count = 8,
        .dma_buf_len = I2S_BUFFER_LEN,
        .use_apll = false
    };

    i2s_pin_config_t pin_config = {
        .bck_io_num = I2S_SCK,
        .ws_io_num = I2S_WS,
        .data_out_num = I2S_PIN_NO_CHANGE,
        .data_in_num = I2S_SD
    };

    esp_err_t err = i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
    if (err != ESP_OK) {
        Serial.printf("i2s_driver_install failed: 0x%x\n", err);
        return;
    }

    err = i2s_set_pin(I2S_PORT, &pin_config);
    if (err != ESP_OK) {
        Serial.printf("i2s_set_pin failed: 0x%x\n", err);
        return;
    }

    i2s_zero_dma_buffer(I2S_PORT);
    Serial.println("I2S mic started.");

    // Pin the mic task to core 1 (core 0 typically handles WiFi/camera server
    // internals) so audio reads don't fight with streaming for CPU time.
    xTaskCreatePinnedToCore(micTask, "micTask", 4096, NULL, 1, NULL, 1);
}
