#include <Arduino.h>
#include "esp_camera.h"
#include "esp_http_server.h"
#include "esp_timer.h"
#include "lwip/sockets.h"

#define PART_BOUNDARY "123456789000000000000987654321"
static const char* _STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* _STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char* _STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static httpd_handle_t camera_httpd = NULL;

static esp_err_t stream_handler(httpd_req_t *req) {
    camera_fb_t *fb = NULL;
    esp_err_t res = ESP_OK;
    char part_buf[64];

    res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
    if (res != ESP_OK) return res;

    httpd_resp_set_hdr(req, "Cache-Control", "no-store");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

    // Disable Nagle's algorithm -- avoids delayed small-chunk sends
    int fd = httpd_req_to_sockfd(req);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    uint32_t frameCount = 0;
    int64_t lastReport = esp_timer_get_time();

    while (true) {
        int64_t captureStart = esp_timer_get_time();

        fb = esp_camera_fb_get();
        if (!fb) {
            Serial.println("Camera capture failed!");
            res = ESP_FAIL;
            break;
        }

        int64_t captureTime = esp_timer_get_time() - captureStart;
        int64_t transmitStart = esp_timer_get_time();

        size_t hlen = snprintf(part_buf, sizeof(part_buf), _STREAM_PART, (unsigned int)fb->len);

        res = httpd_resp_send_chunk(req, part_buf, hlen);
        if (res == ESP_OK) {
            res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
        }
        if (res == ESP_OK) {
            res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
        }

        int64_t transmitTime = esp_timer_get_time() - transmitStart;
        size_t frameSize = fb->len;

        esp_camera_fb_return(fb);
        fb = NULL;

        if (res != ESP_OK) {
            Serial.printf("Transmission failed: %s\n", esp_err_to_name(res));
            break;
        }

        frameCount++;
        if (frameCount % 30 == 0) {
            int64_t now = esp_timer_get_time();
            float fps = 30000000.0 / (now - lastReport);
            Serial.printf(
                "FPS: %.1f | Capture: %.2f ms | Transmit: %.2f ms | JPEG: %u bytes\n",
                fps, captureTime / 1000.0, transmitTime / 1000.0, (unsigned int)frameSize
            );
            lastReport = now;
        }
    }

    Serial.println("Stream handler ended.");
    return res;
}

static esp_err_t capture_handler(httpd_req_t *req) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        Serial.println("Capture failed!");
        return ESP_FAIL;
    }

    Serial.printf("Serving JPEG: %u bytes\n", fb->len);

    httpd_resp_set_type(req, "image/jpeg");
    httpd_resp_set_hdr(req, "Cache-Control", "no-store");

    esp_err_t res = httpd_resp_send(req, (const char*)fb->buf, fb->len);
    esp_camera_fb_return(fb);

    return res;
}

void startCameraServer() {
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();

    config.server_port = 80;
    config.ctrl_port = 32768;
    config.max_open_sockets = 4;
    config.stack_size = 8192;
    config.lru_purge_enable = true;
    config.send_wait_timeout = 5;
    config.recv_wait_timeout = 5;

    httpd_uri_t stream_uri = {
        .uri = "/stream",
        .method = HTTP_GET,
        .handler = stream_handler,
        .user_ctx = NULL
    };

    httpd_uri_t capture_uri = {
        .uri = "/capture",
        .method = HTTP_GET,
        .handler = capture_handler,
        .user_ctx = NULL
    };

    Serial.printf("Starting web server on port: '%d'\n", config.server_port);

    if (httpd_start(&camera_httpd, &config) == ESP_OK) {
        httpd_register_uri_handler(camera_httpd, &stream_uri);
        httpd_register_uri_handler(camera_httpd, &capture_uri);
        Serial.println("Camera stream started at /stream");
    }
}
