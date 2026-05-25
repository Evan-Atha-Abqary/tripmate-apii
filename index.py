from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional, Union
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import os

# Inisialisasi Aplikasi API
app = FastAPI(title="TripMate AI API")

# Setup Jalur Folder (Untuk membaca file .pkl)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'model')

# Load Model AI (Membaca file dari Colab)
try:
    df = joblib.load(os.path.join(MODEL_DIR, 'travel_df.pkl'))
    tfidf = joblib.load(os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'))
    tfidf_matrix = joblib.load(os.path.join(MODEL_DIR, 'tfidf_matrix.pkl'))
except Exception as e:
    print(f"Error memuat model: {e}")

# Format Data JSON yang diharapkan dari Backend Laravel
class UserRequest(BaseModel):
    user_categories: Union[str, List[str]]
    user_province_input: Optional[str] = None
    max_budget: Optional[int] = None
    top_n: Optional[int] = 5

# Endpoint Utama (Untuk mengecek apakah API hidup)
@app.get("/")
def read_root():
    return {"message": "API TripMate AI (Tim PJK-GM025) Aktif dan Berjalan!"}

# Endpoint AI (Untuk meminta rekomendasi wisata)
@app.post("/recommend")
def get_recommendations(req: UserRequest):
    # 1. Inisialisasi Masking (Logika persis seperti di Colab Anda)
    mask = pd.Series(True, index=df.index)

    # 2. Filter Lokasi
    if req.user_province_input:
        location_clean = req.user_province_input.lower().strip()
        mask = mask & (
            df['provinsi'].str.lower().str.contains(location_clean, na=False) |
            df['kota_kabupaten'].str.lower().str.contains(location_clean, na=False)
        )

    # 3. Filter Harga Mutlak
    if req.max_budget is not None:
        mask = mask & (df['price'] <= req.max_budget)

    # Pengecekan jika data tidak ditemukan
    matched_indices = df[mask].index
    if len(matched_indices) == 0:
        return {"error": "Maaf, tidak ada destinasi yang cocok dengan filter lokasi dan budget tersebut."}

    df_filtered = df.loc[matched_indices].reset_index(drop=True)
    matrix_filtered = tfidf_matrix[matched_indices]

    # 4. Penyesuaian Input Kategori (Bisa List tombol atau Teks biasa)
    if isinstance(req.user_categories, list):
        user_input_cleaned = " ".join(req.user_categories).lower()
    else:
        user_input_cleaned = str(req.user_categories).lower()

    # 5. Prediksi Kemiripan (Cosine Similarity)
    user_vector = tfidf.transform([user_input_cleaned])
    similarity_scores = cosine_similarity(user_vector, matrix_filtered).flatten()

    # 6. Ambil Top-N Rekomendasi
    top_indices = similarity_scores.argsort()[::-1][:req.top_n]

    recommendations = df_filtered.iloc[top_indices].copy()
    recommendations['score_akurasi'] = similarity_scores[top_indices]

    # Pilih kolom yang akan dikirim kembali ke Laravel
    output_cols = ['nama_wisata', 'kategori', 'price', 'provinsi', 'kota_kabupaten', 'score_akurasi']
    hasil_akhir = recommendations[output_cols]

    return hasil_akhir.to_dict(orient='records')