#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <ESP32SPISlaveTTS.h>

// === WiFi & Gemini Config ===
const char* ssid = "YOUR_SSID";
const char* password = "YOUR_PASSWORD";
String GEMINI_API_KEY = "YOUR_GEMINI_API_KEY";
String GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key=";

// === Fungsi Aktivasi ===
float sigmoid(float x) {
  return 1.0 / (1.0 + exp(-x));
}

void softmax(float input[], int size, float output[]) {
  float maxVal = input[0];
  for (int i = 1; i < size; i++) if (input[i] > maxVal) maxVal = input[i];

  float sum = 0.0;
  for (int i = 0; i < size; i++) {
    output[i] = exp(input[i] - maxVal);
    sum += output[i];
  }
  for (int i = 0; i < size; i++) output[i] /= sum;
}

// === Struktur NN ===
const int inputSize = 4;
const int hidden1Size = 8;
const int hidden2Size = 8;
const int hidden3Size = 8;
const int outputSize = 4;   // 4 kategori

// === Bobot & Bias (isi dengan hasil training modelmu) ===
float weights_input_h1[4][8] = {
  {-53.95691, 0.50999, 2.39868, -25.38593, -0.36043, -51.18883, -15.81932, -2.86652},
  {-29.92403, -0.44398, 0.00626, -7.46046, 0.36627, 1.55468, -30.11093, -3.10980},
  {-27.45662, -58.94136, 24.93737, 16.88201, 73.59500, -7.54970, 9.34540, 30.85100},
  {-69.59156, 77.76799, -2.94202, 18.10382, 50.01297, -23.16992, -5.79364, -50.18066}
};
float bias_h1[8] = {84.73842, -59.90214, -5.35882, 10.29558, -44.14617, 23.26825, 17.21496, 33.88397};
float weights_h1_h2[8][8] = {
  {-6.44739, 3.03699, -3.59164, -101.69221, 0.27823, -4.91910, -0.62402, 3.57213},
  {-71.20158, -9.92024, 16.61521, 47.11629, 10.87142, -28.11501, -53.27508, 6.72226},
  {25.12466, -31.41153, -142.10534, 8.58911, 13.61871, 60.38787, 9.27664, 12.56991},
  {-5.93555, 1.21042, -2.87178, 4.22168, -1.45206, -2.30033, 3.79445, -14.97117},
  {24.93289, 10.63951, -172.96610, 21.82025, -0.93362, 8.18590, -3.24912, 3.22199},
  {-13.00869, -80.23965, 1.22982, 63.85852, -16.85921, 0.24399, -4.32280, 2.18226},
  {-7.04875, 4.97681, -28.80093, 22.13581, -141.32429, -2.50466, -3.87340, -0.14901},
  {20.91534, -56.67965, -0.06956, 23.75586, 4.22651, -66.46284, 5.52749, -18.63053}
};
float bias_h2[8] = {-28.07790, -4.26305, 0.84090, -57.21560, -8.51160, 3.00738, -9.60901, -0.16105};
float weights_h2_h3[8][8] = {
  {-77.53143, -3.51730, 0.65372, -6.56526, -3.02089, -13.10314, 0.99818, -3.82340},
  {1.83317, 0.05736, -2.88165, 1.12577, -4.52906, -164.45645, -0.44965, -0.11185},
  {-0.20631, 1.09599, -2.08612, 0.23817, -4.93915, -6.30608, -1.18691, -124.06734},
  {-14.17912, -0.31072, 0.62261, 0.01863, -9.62975, -3.89770, -51.57497, -0.19072},
  {-92.45002, -0.65881, -3.69543, 1.24361, -112.40643, -1.66333, 1.84092, -0.63779},
  {0.07799, -0.90379, -106.35043, -0.22921, -0.03450, 4.50708, 0.38194, -39.22089},
  {2.33534, -2.46716, -0.07027, 0.68011, -1.26983, -103.36375, -2.24428, -6.93542},
  {1.89731, -0.79536, 2.38115, -0.81964, -2.78256, -6.06863, 0.64560, -105.82972}
};
float bias_h3[8] = {-3.77808, -3.58778, -3.37669, -4.27182, -2.10820, -1.57470, -3.66588, -2.71677};
float weights_h3_out[8] = {-2.89808, -5.73881, -5.14570, -5.24071, -3.39198, -1.35072, -4.51806, -4.38874};
float bias_output[4] = { /* TODO: isi */ };

// === Normalisasi ===
float normalize(float value, float min, float max) {
  return (value - min) / (max - min);
}

// === Prediksi NN ===
void predict(float input[], float result[]) {
  float h1[hidden1Size], h2[hidden2Size], h3[hidden3Size], out[outputSize];

  // Hidden 1
  for (int i = 0; i < hidden1Size; i++) {
    h1[i] = bias_h1[i];
    for (int j = 0; j < inputSize; j++) h1[i] += input[j] * weights_input_h1[j][i];
    h1[i] = sigmoid(h1[i]);
  }

  // Hidden 2
  for (int i = 0; i < hidden2Size; i++) {
    h2[i] = bias_h2[i];
    for (int j = 0; j < hidden1Size; j++) h2[i] += h1[j] * weights_h1_h2[j][i];
    h2[i] = sigmoid(h2[i]);
  }

  // Hidden 3
  for (int i = 0; i < hidden3Size; i++) {
    h3[i] = bias_h3[i];
    for (int j = 0; j < hidden2Size; j++) h3[i] += h2[j] * weights_h2_h3[j][i];
    h3[i] = sigmoid(h3[i]);
  }

  // Output (softmax)
  for (int i = 0; i < outputSize; i++) {
    out[i] = bias_output[i];
    for (int j = 0; j < hidden3Size; j++) out[i] += h3[j] * weights_h3_out[j][i];
  }

  softmax(out, outputSize, result);
}

// === Interpretasi Label ===
String interpretResult(int label) {
  switch (label) {
    case 0: return "Urine Normal";
    case 1: return "Indikasi Diabetes";
    case 2: return "Indikasi Infeksi Saluran Kemih";
    case 3: return "Indikasi Batu Ginjal";
    default: return "Tidak diketahui";
  }
}

// === Pin Sensor ===
#define PH_PIN A0
#define COLOR_PIN A1
#define LOADCELL_PIN A2
#define EXTRA_PIN A3

// === Range Normalisasi (kalibrasi sensor nyata) ===
float phMin = 0.0, phMax = 14.0;
float colorMin = 0.0, colorMax = 1023.0;
float loadMin = 0.0, loadMax = 500.0;
float extraMin = 0.0, extraMax = 1023.0;

// === TTS object ===
ESP32SPISlaveTTS tts;

// === Kirim prompt ke Gemini ===
String sendToGemini(String prompt) {
  if (WiFi.status() != WL_CONNECTED) return "WiFi not connected";

  HTTPClient http;
  http.begin(GEMINI_URL + GEMINI_API_KEY);
  http.addHeader("Content-Type", "application/json");

  String body = "{\"contents\":[{\"parts\":[{\"text\":\"" + prompt + "\"}]}]}";
  int httpResponseCode = http.POST(body);
  String response = "";

  if (httpResponseCode > 0) {
    response = http.getString();

    DynamicJsonDocument doc(4096);
    deserializeJson(doc, response);
    const char* text = doc["candidates"][0]["content"]["parts"][0]["text"];
    if (text) response = String(text);
  } else {
    response = "Error: " + String(httpResponseCode);
  }

  http.end();
  return response;
}

void setup() {
  Serial.begin(115200);
  WiFi.begin(ssid, password);

  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nConnected!");

  tts.begin();
}

void loop() {
  // === Baca Sensor ===
  float phValue = analogRead(PH_PIN);
  float colorValue = analogRead(COLOR_PIN);
  float loadValue = analogRead(LOADCELL_PIN);
  float extraValue = analogRead(EXTRA_PIN);

  // === Normalisasi Input ===
  float input[inputSize];
  input[0] = normalize(phValue, phMin, phMax);
  input[1] = normalize(colorValue, colorMin, colorMax);
  input[2] = normalize(loadValue, loadMin, loadMax);
  input[3] = normalize(extraValue, extraMin, extraMax);

  // === Prediksi ===
  float result[outputSize];
  predict(input, result);

  int label = 0;
  float maxProb = result[0];
  for (int i = 1; i < outputSize; i++) {
    if (result[i] > maxProb) {
      maxProb = result[i];
      label = i;
    }
  }

  String diagnosis = interpretResult(label);
  Serial.print("Hasil Diagnosa: ");
  Serial.print(diagnosis);
  Serial.print(" | Probabilitas: ");
  Serial.println(maxProb, 4);

  // === Kirim ke Gemini ===
  String prompt = "Hasil analisis urine: " + diagnosis +
                  ". Berikan penjelasan singkat tentang kondisi pasien.";
  String jawaban = sendToGemini(prompt);

  Serial.println("Gemini AI Response:");
  Serial.println(jawaban);

  // === Ucapkan dengan TTS ===
  tts.say(jawaban.c_str());

  delay(10000); // tunggu sebelum baca lagi
}
