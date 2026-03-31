/*
  =============================================================================
    ESP32-CAM LEAF HEALTH SPRAY CONTROL SYSTEM
    
    Full pipeline:
      1. ESP32-CAM captures image
      2. Sends image via HTTP POST to Python ML server
      3. Receives classification signal (H / L / S)
      4. Controls relay module to spray pump/nozzle:
         - H (Healthy)      → No spray
         - L (Light Stress)  → Spray for 2 seconds
         - S (High Stress)   → Spray for 5 seconds
    
    Hardware:
      - ESP32-CAM (AI-Thinker module)
      - Relay module on GPIO 12 (avoid GPIO 4 = flash LED)
      - Pump + Nozzle connected via relay
      
    Wiring:
      ESP32-CAM GPIO 12  →  Relay IN
      ESP32-CAM GPIO 4   →  Flash LED (built-in, used as status)
      ESP32-CAM GPIO 33  →  Built-in red LED (status indicator)
      
    ⚠ IMPORTANT: Update WiFi credentials and server IP below!
  =============================================================================
*/

#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

// ═══════════════════════════════════════════════════════════════════════════
//   CONFIGURATION — UPDATE THESE VALUES
// ═══════════════════════════════════════════════════════════════════════════

// WiFi credentials
const char* WIFI_SSID     = "YOUR_WIFI_SSID";      // ← Change this
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";   // ← Change this

// Python ML server address (IP of the PC running detect_and_spray.py)
const char* SERVER_URL = "http://192.168.1.100:5000/predict";  // ← Change IP

// ═══════════════════════════════════════════════════════════════════════════
//   PIN CONFIGURATION (AI-Thinker ESP32-CAM)
// ═══════════════════════════════════════════════════════════════════════════

// Camera pins for AI-Thinker ESP32-CAM
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// Relay and LED pins
#define RELAY_PIN         12    // GPIO 12 → Relay module IN (pump control)
#define FLASH_LED_PIN      4    // GPIO 4  → Built-in flash LED
#define STATUS_LED_PIN    33    // GPIO 33 → Built-in red LED

// ═══════════════════════════════════════════════════════════════════════════
//   TIMING CONFIGURATION
// ═══════════════════════════════════════════════════════════════════════════

#define CAPTURE_INTERVAL_MS   5000   // Capture & classify every 5 seconds
#define LIGHT_SPRAY_MS        2000   // Spray duration for light stress
#define HIGH_SPRAY_MS         5000   // Spray duration for high stress
#define COOLDOWN_MS           3000   // Min time between sprays
#define WIFI_RETRY_DELAY_MS   500    // WiFi connection retry delay
#define WIFI_MAX_RETRIES      40     // Max WiFi connection attempts

// ═══════════════════════════════════════════════════════════════════════════
//   STATE VARIABLES
// ═══════════════════════════════════════════════════════════════════════════

unsigned long lastCaptureTime   = 0;
unsigned long lastSprayTime     = 0;
bool          isSpraying        = false;
unsigned long sprayStartTime    = 0;
unsigned long sprayDuration     = 0;
char          lastSignal        = ' ';
int           successCount      = 0;
int           failCount         = 0;

// ═══════════════════════════════════════════════════════════════════════════
//   SETUP
// ═══════════════════════════════════════════════════════════════════════════

void setup() {
    Serial.begin(115200);
    Serial.println("\n===========================================");
    Serial.println("  ESP32-CAM Leaf Health Spray Controller");
    Serial.println("===========================================");
    
    // Configure GPIO pins
    pinMode(RELAY_PIN, OUTPUT);
    pinMode(FLASH_LED_PIN, OUTPUT);
    pinMode(STATUS_LED_PIN, OUTPUT);
    
    // Ensure relay is OFF at startup
    digitalWrite(RELAY_PIN, LOW);
    digitalWrite(FLASH_LED_PIN, LOW);
    digitalWrite(STATUS_LED_PIN, LOW);
    
    // Initialize camera
    if (!initCamera()) {
        Serial.println("❌ Camera init failed! Restarting...");
        delay(2000);
        ESP.restart();
    }
    
    // Connect to WiFi
    connectWiFi();
    
    // Check server connectivity
    checkServerStatus();
    
    Serial.println("\n✅ System ready! Starting detection loop...");
    Serial.println("===========================================\n");
    
    // Startup blink
    for (int i = 0; i < 3; i++) {
        digitalWrite(STATUS_LED_PIN, LOW);  // LED is active LOW on GPIO 33
        delay(200);
        digitalWrite(STATUS_LED_PIN, HIGH);
        delay(200);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//   MAIN LOOP
// ═══════════════════════════════════════════════════════════════════════════

void loop() {
    unsigned long currentTime = millis();
    
    // ── Handle active spray timing ──
    if (isSpraying) {
        if (currentTime - sprayStartTime >= sprayDuration) {
            stopSpray();
        }
        // Don't capture while spraying
        return;
    }
    
    // ── Capture & classify at interval ──
    if (currentTime - lastCaptureTime >= CAPTURE_INTERVAL_MS) {
        lastCaptureTime = currentTime;
        captureAndClassify();
    }
    
    // ── Check WiFi connection ──
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("⚠ WiFi disconnected! Reconnecting...");
        connectWiFi();
    }
    
    delay(100);  // Small delay to prevent watchdog timeout
}

// ═══════════════════════════════════════════════════════════════════════════
//   CAMERA INITIALIZATION
// ═══════════════════════════════════════════════════════════════════════════

bool initCamera() {
    Serial.println("\n📷 Initializing camera...");
    
    camera_config_t config;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer   = LEDC_TIMER_0;
    config.pin_d0       = Y2_GPIO_NUM;
    config.pin_d1       = Y3_GPIO_NUM;
    config.pin_d2       = Y4_GPIO_NUM;
    config.pin_d3       = Y5_GPIO_NUM;
    config.pin_d4       = Y6_GPIO_NUM;
    config.pin_d5       = Y7_GPIO_NUM;
    config.pin_d6       = Y8_GPIO_NUM;
    config.pin_d7       = Y9_GPIO_NUM;
    config.pin_xclk     = XCLK_GPIO_NUM;
    config.pin_pclk     = PCLK_GPIO_NUM;
    config.pin_vsync    = VSYNC_GPIO_NUM;
    config.pin_href     = HREF_GPIO_NUM;
    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;
    config.pin_pwdn     = PWDN_GPIO_NUM;
    config.pin_reset    = RESET_GPIO_NUM;
    config.xclk_freq_hz = 20000000;
    config.pixel_format = PIXFORMAT_JPEG;
    config.grab_mode    = CAMERA_GRAB_LATEST;
    
    // Use lower resolution for faster transfer & classification
    // The ML model resizes to 224x224 anyway
    if (psramFound()) {
        config.frame_size   = FRAMESIZE_VGA;   // 640x480
        config.jpeg_quality = 12;              // 0-63, lower = better quality
        config.fb_count     = 2;
        Serial.println("  PSRAM found → VGA resolution, 2 frame buffers");
    } else {
        config.frame_size   = FRAMESIZE_QVGA;  // 320x240
        config.jpeg_quality = 15;
        config.fb_count     = 1;
        Serial.println("  No PSRAM → QVGA resolution, 1 frame buffer");
    }
    
    esp_err_t err = esp_camera_init(&config);
    if (err != ESP_OK) {
        Serial.printf("  Camera init error 0x%x\n", err);
        return false;
    }
    
    // Adjust camera settings for leaf photography
    sensor_t *s = esp_camera_sensor_get();
    if (s) {
        s->set_brightness(s, 1);    // Slightly brighter
        s->set_contrast(s, 1);      // Slightly more contrast
        s->set_saturation(s, 1);    // Slightly more color
        s->set_whitebal(s, 1);      // Auto white balance ON
        s->set_awb_gain(s, 1);      // AWB gain ON
        s->set_wb_mode(s, 0);       // Auto WB mode
        s->set_exposure_ctrl(s, 1); // Auto exposure ON
        s->set_aec2(s, 1);          // AEC DSP ON
        s->set_gain_ctrl(s, 1);     // Auto gain ON
    }
    
    Serial.println("  ✅ Camera initialized successfully!");
    return true;
}

// ═══════════════════════════════════════════════════════════════════════════
//   WIFI CONNECTION
// ═══════════════════════════════════════════════════════════════════════════

void connectWiFi() {
    Serial.printf("\n📶 Connecting to WiFi: %s", WIFI_SSID);
    
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    
    int retries = 0;
    while (WiFi.status() != WL_CONNECTED && retries < WIFI_MAX_RETRIES) {
        delay(WIFI_RETRY_DELAY_MS);
        Serial.print(".");
        retries++;
        
        // Blink LED while connecting
        digitalWrite(STATUS_LED_PIN, retries % 2 == 0 ? LOW : HIGH);
    }
    
    if (WiFi.status() == WL_CONNECTED) {
        Serial.println("\n  ✅ WiFi connected!");
        Serial.print("  IP Address: ");
        Serial.println(WiFi.localIP());
        Serial.printf("  Signal strength: %d dBm\n", WiFi.RSSI());
        digitalWrite(STATUS_LED_PIN, HIGH);  // LED off (active LOW)
    } else {
        Serial.println("\n  ❌ WiFi connection failed!");
        Serial.println("  Check SSID and password. Restarting...");
        delay(3000);
        ESP.restart();
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//   SERVER STATUS CHECK
// ═══════════════════════════════════════════════════════════════════════════

void checkServerStatus() {
    Serial.println("\n🔍 Checking ML server connectivity...");
    
    HTTPClient http;
    
    // Build status URL from server URL (replace /predict with /status)
    String statusUrl = String(SERVER_URL);
    statusUrl.replace("/predict", "/status");
    
    http.begin(statusUrl);
    http.setTimeout(5000);
    
    int httpCode = http.GET();
    
    if (httpCode == HTTP_CODE_OK) {
        String response = http.getString();
        Serial.println("  ✅ ML server is running!");
        Serial.println("  Response: " + response);
    } else if (httpCode > 0) {
        Serial.printf("  ⚠ Server responded with code: %d\n", httpCode);
    } else {
        Serial.printf("  ⚠ Cannot reach server: %s\n", http.errorToString(httpCode).c_str());
        Serial.println("  Make sure detect_and_spray.py is running on your PC.");
        Serial.printf("  Server URL: %s\n", SERVER_URL);
    }
    
    http.end();
}

// ═══════════════════════════════════════════════════════════════════════════
//   CAPTURE IMAGE & SEND TO ML SERVER
// ═══════════════════════════════════════════════════════════════════════════

void captureAndClassify() {
    Serial.println("\n📸 Capturing image...");
    
    // Flash LED ON briefly for capture
    digitalWrite(FLASH_LED_PIN, HIGH);
    delay(100);
    
    // Capture image
    camera_fb_t *fb = esp_camera_fb_get();
    
    // Flash LED OFF
    digitalWrite(FLASH_LED_PIN, LOW);
    
    if (!fb) {
        Serial.println("  ❌ Camera capture failed!");
        failCount++;
        return;
    }
    
    Serial.printf("  Image size: %d bytes (%dx%d)\n", fb->len, fb->width, fb->height);
    
    // ── Send image to ML server via HTTP POST ──
    if (WiFi.status() == WL_CONNECTED) {
        HTTPClient http;
        http.begin(SERVER_URL);
        http.addHeader("Content-Type", "image/jpeg");
        http.setTimeout(10000);  // 10 second timeout for ML inference
        
        Serial.println("  📡 Sending to ML server...");
        
        int httpCode = http.POST(fb->buf, fb->len);
        
        if (httpCode == HTTP_CODE_OK) {
            String response = http.getString();
            Serial.println("  ✅ Server response: " + response);
            
            // Parse JSON response
            processServerResponse(response);
            successCount++;
            
        } else if (httpCode > 0) {
            Serial.printf("  ❌ Server error (HTTP %d): %s\n", 
                         httpCode, http.getString().c_str());
            failCount++;
        } else {
            Serial.printf("  ❌ Connection failed: %s\n", 
                         http.errorToString(httpCode).c_str());
            failCount++;
        }
        
        http.end();
    } else {
        Serial.println("  ❌ WiFi not connected!");
        failCount++;
    }
    
    // Return frame buffer to driver
    esp_camera_fb_return(fb);
    
    // Print stats
    Serial.printf("  Stats: %d success, %d failed\n", successCount, failCount);
}

// ═══════════════════════════════════════════════════════════════════════════
//   PROCESS ML SERVER RESPONSE
// ═══════════════════════════════════════════════════════════════════════════

void processServerResponse(String response) {
    // Parse JSON response from Python server
    StaticJsonDocument<512> doc;
    DeserializationError error = deserializeJson(doc, response);
    
    if (error) {
        Serial.printf("  ❌ JSON parse error: %s\n", error.c_str());
        return;
    }
    
    const char* signal     = doc["signal"];
    const char* label      = doc["label"];
    float       confidence = doc["confidence"];
    int         sprayMs    = doc["spray_ms"];
    const char* action     = doc["action"];
    
    Serial.println("\n  ╔════════════════════════════════════╗");
    Serial.printf("  ║  Signal:     %s                       ║\n", signal);
    Serial.printf("  ║  Class:      %-22s ║\n", label);
    Serial.printf("  ║  Confidence: %.1f%%                  ║\n", confidence * 100);
    Serial.printf("  ║  Action:     %-22s ║\n", action);
    Serial.println("  ╚════════════════════════════════════╝");
    
    // ── Execute spray decision ──
    char sig = signal[0];
    lastSignal = sig;
    
    switch (sig) {
        case 'H':
            // HEALTHY — No spray
            Serial.println("  🟢 Healthy leaf — No spray needed");
            blinkLED(STATUS_LED_PIN, 1, 300);  // Single blink = healthy
            break;
            
        case 'L':
            // LIGHT STRESS — Spray for 2 seconds
            if (canSpray()) {
                Serial.println("  🟡 Light stress — Spraying for 2 seconds");
                startSpray(LIGHT_SPRAY_MS);
            } else {
                Serial.println("  🟡 Light stress — COOLDOWN active, skipping");
            }
            break;
            
        case 'S':
            // HIGH STRESS — Spray for 5 seconds
            if (canSpray()) {
                Serial.println("  🔴 High stress — Spraying for 5 seconds");
                startSpray(HIGH_SPRAY_MS);
            } else {
                Serial.println("  🔴 High stress — COOLDOWN active, skipping");
            }
            break;
            
        default:
            Serial.printf("  ❌ Unknown signal: %c\n", sig);
            break;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//   SPRAY CONTROL (RELAY)
// ═══════════════════════════════════════════════════════════════════════════

bool canSpray() {
    // Edge control: enforce cooldown between sprays
    unsigned long timeSinceLastSpray = millis() - lastSprayTime;
    return timeSinceLastSpray >= COOLDOWN_MS;
}

void startSpray(unsigned long duration) {
    // Activate relay (pump ON)
    digitalWrite(RELAY_PIN, HIGH);
    isSpraying = true;
    sprayStartTime = millis();
    sprayDuration = duration;
    lastSprayTime = sprayStartTime;
    
    Serial.printf("  💦 SPRAY ON — Duration: %lu ms\n", duration);
    
    // Status LED ON while spraying
    digitalWrite(STATUS_LED_PIN, LOW);  // Active LOW
}

void stopSpray() {
    // Deactivate relay (pump OFF)
    digitalWrite(RELAY_PIN, LOW);
    isSpraying = false;
    
    Serial.println("  💦 SPRAY OFF");
    
    // Status LED OFF
    digitalWrite(STATUS_LED_PIN, HIGH);  // Active LOW
}

// ═══════════════════════════════════════════════════════════════════════════
//   UTILITY FUNCTIONS
// ═══════════════════════════════════════════════════════════════════════════

void blinkLED(int pin, int times, int delayMs) {
    for (int i = 0; i < times; i++) {
        digitalWrite(pin, LOW);   // ON (active LOW)
        delay(delayMs);
        digitalWrite(pin, HIGH);  // OFF
        delay(delayMs);
    }
}
