from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import json
import os
import numpy as np

# Inisialisasi Aplikasi Flask
app = Flask(__name__)
CORS(app)  # Izinkan React (Frontend) mengakses Backend ini

# --- KONFIGURASI FILE ---
MODEL_PATH = 'model_knn_iris.pkl'
METRICS_PATH = 'model_metrics.json'
AVERAGES_PATH = 'class_averages.json'

# --- 1. LOAD MODEL KNN ---
print("🔄 Memuat Model dan Data...")
model = None
try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("   ✅ Model KNN berhasil dimuat!")
    else:
        print(f"   ❌ Error: File '{MODEL_PATH}' tidak ditemukan.")
except Exception as e:
    print(f"   ❌ Error saat memuat model: {e}")

# --- 2. LOAD METRICS (Laporan Akurasi) ---
metrics_data = {}
try:
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            metrics_data = json.load(f)
        print("   ✅ Data Metrics berhasil dimuat!")
    else:
        print(f"   ⚠️ Warning: File '{METRICS_PATH}' tidak ditemukan.")
except Exception as e:
    print(f"   ❌ Error memuat metrics: {e}")

# --- 3. LOAD AVERAGES (Untuk Dropdown Auto-fill) ---
averages_data = {}
try:
    if os.path.exists(AVERAGES_PATH):
        with open(AVERAGES_PATH, 'r') as f:
            averages_data = json.load(f)
        print("   ✅ Data Averages berhasil dimuat!")
    else:
        print(f"   ⚠️ Warning: File '{AVERAGES_PATH}' tidak ditemukan.")
except Exception as e:
    print(f"   ❌ Error memuat averages: {e}")


# ================= ROUTE / ENDPOINT =================

@app.route('/')
def home():
    return "🚀 Backend Flask Berjalan! Siap melayani React."

# Endpoint 1: Melakukan Prediksi
@app.route('/predict', methods=['POST'])
def predict():
    # Cek apakah model sudah ada
    if not model:
        return jsonify({'status': 'error', 'message': 'Model belum dimuat di server.'}), 500
    
    try:
        # Ambil data JSON dari React
        data = request.json
        
        # Konversi data input ke float
        features = [
            float(data['sepalLength']),
            float(data['sepalWidth']),
            float(data['petalLength']),
            float(data['petalWidth'])
        ]
        
        # Lakukan Prediksi
        # Input harus berupa array 2D, makanya pakai [features]
        prediction = model.predict([features])
        
        # Kembalikan hasil
        return jsonify({
            'status': 'success',
            'prediction': prediction[0]
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

# Endpoint 2: Mengambil Data Metrics (Akurasi, Precision, dll)
@app.route('/metrics', methods=['GET'])
def get_metrics():
    if not metrics_data:
        return jsonify({'error': 'Data metrics tidak tersedia'}), 404
    return jsonify(metrics_data)

# Endpoint 3: Mengambil Data Rata-rata (Untuk Dropdown Auto-fill)
@app.route('/averages', methods=['GET'])
def get_averages():
    if not averages_data:
        return jsonify({'error': 'Data averages tidak tersedia'}), 404
    return jsonify(averages_data)

# Jalankan Server
if __name__ == '__main__':
    print("🚀 Server Flask berjalan di port 5000...")
    app.run(debug=True, port=5000)