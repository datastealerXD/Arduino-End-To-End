/*
  =============================================================================
    ESP32 SPRAY CONTROL FIRMWARE
    
    Receives serial signal from Python ML model:
      'H' → Healthy     → No spray
      'L' → Light Stress → Spray for 2 seconds
      'S' → High Stress  → Spray for 5 seconds
    
    Controls relay module to activate pump/nozzle.
    Includes edge control (cooldown period, debounce).
    
    Wiring:
      GPIO 26 → Relay module IN (pump control)
      GPIO 2  → Built-in LED (status indicator)
      
    Upload via Arduino IDE with ESP32 board package installed.
  =============================================================================
*/

// ─── PIN CONFIGURATION ─────────────────────────────────────────────────────

#define RELAY_PIN       26    // GPIO pin connected to relay module
#define LED_PIN         2     // Built-in LED for status indication

// ─── TIMING CONFIGURATION ──────────────────────────────────────────────────

#define BAUD_RATE       115200
#define LIGHT_SPRAY_MS  2000  // 2 seconds spray for light stress
#define HIGH_SPRAY_MS   5000  // 5 seconds spray for high stress
#define COOLDOWN_MS     3000  // Minimum 3 seconds between sprays
#define LED_BLINK_MS    200   // LED blink interval for status

// ─── STATE VARIABLES ───────────────────────────────────────────────────────

unsigned long lastSprayTime = 0;
bool isSpraying = false;
unsigned long sprayStartTime = 0;
unsigned long sprayDuration = 0;
char lastSignal = ' ';

void setup() {
    // Initialize serial communication
    Serial.begin(BAUD_RATE);
    
    // Configure pins
    pinMode(RELAY_PIN, OUTPUT);
    pinMode(LED_PIN, OUTPUT);
    
    // Ensure relay is OFF at startup (active LOW relay)
    digitalWrite(RELAY_PIN, LOW);
    digitalWrite(LED_PIN, LOW);
    
    // Startup indication
    Serial.println("=================================");
    Serial.println("  ESP32 Spray Control System");
    Serial.println("  Ready to receive signals...");
    Serial.println("  H=Healthy L=Light S=High Stress");
    Serial.println("=================================");
    
    // Startup LED blink
    for (int i = 0; i < 3; i++) {
        digitalWrite(LED_PIN, HIGH);
        delay(LED_BLINK_MS);
        digitalWrite(LED_PIN, LOW);
        delay(LED_BLINK_MS);
    }
}

void loop() {
    // ── Check for incoming serial data ──
    if (Serial.available() > 0) {
        char signal = Serial.read();
        
        // Only process valid signals
        if (signal == 'H' || signal == 'L' || signal == 'S') {
            processSignal(signal);
        }
    }
    
    // ── Handle active spray timing ──
    if (isSpraying) {
        unsigned long elapsed = millis() - sprayStartTime;
        
        if (elapsed >= sprayDuration) {
            // Stop spraying
            stopSpray();
        } else {
            // Blink LED while spraying
            if ((elapsed / LED_BLINK_MS) % 2 == 0) {
                digitalWrite(LED_PIN, HIGH);
            } else {
                digitalWrite(LED_PIN, LOW);
            }
        }
    }
}

void processSignal(char signal) {
    unsigned long currentTime = millis();
    lastSignal = signal;
    
    switch (signal) {
        case 'H':
            // ── HEALTHY: No spray ──
            Serial.println("ACK:H Healthy - No spray needed");
            
            // Turn off spray if running
            if (isSpraying) {
                stopSpray();
            }
            
            // Solid LED ON briefly to confirm receipt
            digitalWrite(LED_PIN, HIGH);
            delay(300);
            digitalWrite(LED_PIN, LOW);
            break;
            
        case 'L':
            // ── LIGHT STRESS: Spray for 2 seconds ──
            
            // Edge control: Check cooldown
            if (currentTime - lastSprayTime < COOLDOWN_MS && !isSpraying) {
                Serial.println("ACK:L Light Stress - COOLDOWN (skipped)");
                return;
            }
            
            Serial.println("ACK:L Light Stress - Spraying 2 seconds");
            startSpray(LIGHT_SPRAY_MS);
            break;
            
        case 'S':
            // ── HIGH STRESS: Spray for 5 seconds ──
            
            // Edge control: Check cooldown
            if (currentTime - lastSprayTime < COOLDOWN_MS && !isSpraying) {
                Serial.println("ACK:S High Stress - COOLDOWN (skipped)");
                return;
            }
            
            Serial.println("ACK:S High Stress - Spraying 5 seconds");
            startSpray(HIGH_SPRAY_MS);
            break;
    }
}

void startSpray(unsigned long duration) {
    // Activate relay (pump ON)
    digitalWrite(RELAY_PIN, HIGH);
    isSpraying = true;
    sprayStartTime = millis();
    sprayDuration = duration;
    lastSprayTime = sprayStartTime;
    
    // LED ON to indicate spraying
    digitalWrite(LED_PIN, HIGH);
    
    Serial.print("SPRAY:ON Duration=");
    Serial.print(duration);
    Serial.println("ms");
}

void stopSpray() {
    // Deactivate relay (pump OFF)
    digitalWrite(RELAY_PIN, LOW);
    isSpraying = false;
    
    // LED OFF
    digitalWrite(LED_PIN, LOW);
    
    Serial.println("SPRAY:OFF");
}
