
#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>
#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>

#include <ctype.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>

#include "animation.h"
#include "face.h"
#include "secrets.h"
#include "servo.h"

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1

constexpr uint16_t UDP_PORT = 10000;
constexpr unsigned long WIFI_RECONNECT_INTERVAL_MS = 5000;

Adafruit_SH1106G display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);
WiFiUDP udp;

Face face(display);
Animation animation(face);
ServoController servoController;

bool displayReady = false;
bool udpListening = false;
unsigned long lastWifiAttempt = 0;

// --------------------------------------------------
// Expression parsing
// --------------------------------------------------

bool parseExpression(char *command, Expression &expression)
{
  if (strcmp(command, "LISTENING") == 0)
  {
    expression = Expression::Listening;
  }
  else if (strcmp(command, "HAPPY") == 0)
  {
    expression = Expression::Happy;
  }
  else if (strcmp(command, "SAD") == 0)
  {
    expression = Expression::Sad;
  }
  else if (strcmp(command, "ANGRY") == 0)
  {
    expression = Expression::Angry;
  }
  else if (strcmp(command, "CONCERNED") == 0)
  {
    expression = Expression::Concerned;
  }
  else if (strcmp(command, "SURPRISED") == 0)
  {
    expression = Expression::Surprised;
  }
  else if (strcmp(command, "DISPLEASED") == 0)
  {
    expression = Expression::Displeased;
  }
  else if (strcmp(command, "EXCITED") == 0)
  {
    expression = Expression::Excited;
  }
  else
  {
    return false;
  }

  return true;
}

// BPM is retained for future work; it does not select a servo mode.
bool parseBPM(const char *command, float &bpm)
{
  char *endPointer;
  const float parsedBPM = strtof(command + 4, &endPointer);

  if (endPointer == command + 4 ||
      *endPointer != '\0' ||
      !isfinite(parsedBPM))
  {
    return false;
  }

  bpm = parsedBPM;
  return true;
}

// --------------------------------------------------
// UDP command reception
// --------------------------------------------------

void receiveCommand()
{
  const int packetSize = udp.parsePacket();

  if (packetSize <= 0)
  {
    return;
  }

  char command[20];

  if (packetSize >= static_cast<int>(sizeof(command)))
  {
    while (udp.available())
    {
      udp.read();
    }

    Serial.println("Ignored oversized command");
    return;
  }

  const int bytesRead = udp.read(
      reinterpret_cast<uint8_t *>(command),
      sizeof(command) - 1);

  if (bytesRead != packetSize)
  {
    Serial.println("Unable to read complete command");
    return;
  }

  command[bytesRead] = '\0';

  // Remove leading and trailing whitespace.
  int start = 0;

  while (command[start] != '\0' &&
         isspace(static_cast<unsigned char>(command[start])))
  {
    ++start;
  }

  int end = bytesRead;

  while (end > start &&
         isspace(static_cast<unsigned char>(command[end - 1])))
  {
    command[--end] = '\0';
  }

  if (start > 0)
  {
    memmove(command, command + start, end - start + 1);
  }

  // Convert command to uppercase.
  for (int index = 0; command[index] != '\0'; ++index)
  {
    command[index] = static_cast<char>(
        toupper(static_cast<unsigned char>(command[index])));
  }

  if (strncmp(command, "BPM:", 4) == 0)
  {
    float bpm;
    if (!parseBPM(command, bpm))
    {
      Serial.println("Invalid BPM command");
      return;
    }

    if (bpm < 0.0f)
    {
      Serial.println("Ignored negative BPM");
      return;
    }

    servoController.setBPM(bpm);
    Serial.print("Stored BPM for future use: ");
    Serial.println(bpm);
    return;
  }

  if (strcmp(command, "WAVE") == 0)
  {
    servoController.triggerWave();
    return;
  }

  if (strcmp(command, "DANCE") == 0)
  {
    servoController.startDance();
    return;
  }

  if (strcmp(command, "STOP") == 0)
  {
    servoController.stopMovement();
    return;
  }

  // Otherwise, interpret it as an expression.
  Expression expression;

  if (!parseExpression(command, expression))
  {
    Serial.print("Ignored invalid command: ");
    Serial.println(command);
    return;
  }

  if (animation.setExpression(expression))
  {
    Serial.print("Expression changed: ");
    Serial.println(command);
  }
}

// --------------------------------------------------
// Wi-Fi management
// --------------------------------------------------

void maintainWifi(unsigned long currentTime)
{
  if (WiFi.status() == WL_CONNECTED)
  {
    if (!udpListening)
    {
      if (udp.begin(UDP_PORT))
      {
        udpListening = true;

        Serial.print("OLED UDP listening on port ");
        Serial.println(UDP_PORT);

        Serial.print("ESP32 IP: ");
        Serial.println(WiFi.localIP());
      }
      else
      {
        Serial.println("Unable to start OLED UDP listener");
      }
    }

    return;
  }

  if (udpListening)
  {
    udp.stop();
    udpListening = false;
  }

  if (currentTime - lastWifiAttempt >= WIFI_RECONNECT_INTERVAL_MS)
  {
    lastWifiAttempt = currentTime;

    Serial.println("Wi-Fi disconnected; attempting reconnect");

    WiFi.reconnect();
  }
}

// --------------------------------------------------
// Setup
// --------------------------------------------------

void setup()
{
  Serial.begin(115200);

  Wire.begin(21, 22);

  servoController.begin();

  if (!display.begin(0x3C, true))
  {
    Serial.println("OLED not found; continuing without display");
  }
  else
  {
    displayReady = true;

    randomSeed(micros());

    animation.begin();
  }

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  lastWifiAttempt = millis();
}

// --------------------------------------------------
// Main loop
// --------------------------------------------------

void loop()
{
  const unsigned long currentTime = millis();

  maintainWifi(currentTime);

  if (udpListening)
  {
    receiveCommand();
  }

  if (displayReady)
  {
    animation.update(currentTime);
  }

  // Update servo motion without blocking display animation or UDP reception.
  servoController.update(currentTime);

  yield();
}
