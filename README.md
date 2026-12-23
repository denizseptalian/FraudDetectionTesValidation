# Evaluasi Model Deteksi Fraud

Aplikasi Streamlit untuk mengevaluasi model deteksi fraud yang sudah dilatih (stacking ensemble). Pengguna mengunggah data uji berformat CSV atau XLSX, lalu aplikasi menampilkan confusion matrix dan classification report.

## Isi repositori

- `FraudDetection.py`: aplikasi Streamlit
- `stacking_model.pkl`: model stacking yang sudah dilatih
- `requirements.txt`: daftar paket Python (scikit-learn 1.6.1, xgboost)

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
streamlit run FraudDetection.py
```
