# Asisten AI Pribadi

Aplikasi Streamlit untuk mencari informasi dalam dokumen `.docx`, `.doc`, `.txt`,
Google Docs, dan `.pdf` di Google Drive menggunakan LangChain, FAISS, dan Google Gemini. Aplikasi dapat membantu mencari
lirik, hukum, cerita, quotes, dan catatan berbahasa Indonesia maupun Sunda.

## Persiapan

1. Gunakan Python 3.10 atau lebih baru.
2. Buat virtual environment dan pasang dependensi:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Buat Google Cloud service account, aktifkan Google Drive API, lalu berikan
   akses **Viewer** ke folder Drive yang akan dibaca. Folder bersama juga harus
   dibagikan langsung kepada alamat email service account.
4. Siapkan API key Google Gemini dari Google AI Studio.
5. Atur variabel lingkungan berikut:

   ```bash
   export GOOGLE_API_KEY="API_KEY_GEMINI"
   export GOOGLE_DRIVE_FOLDER_ID="ID_FOLDER_GOOGLE_DRIVE"
   export GOOGLE_APPLICATION_CREDENTIALS="/path/ke/service-account.json"
   ```

   Di Windows PowerShell, gunakan `$env:GOOGLE_API_KEY="..."` dan format
   `$env:GOOGLE_APPLICATION_CREDENTIALS="C:\path\service-account.json"`.
   Sebagai alternatif untuk kredensial service account, isi
   `GOOGLE_SERVICE_ACCOUNT_JSON` dengan konten JSON kredensial. Jangan commit
   API key atau file kredensial ke Git.

   API key Gemini juga dapat diganti dari **Menu Pengaturan Instan** di aplikasi
   setelah memasukkan sandi pengaturan. Key yang disimpan dari menu tersebut
   menjadi prioritas sampai pengguna memilih kembali key dari konfigurasi server.
   Menu yang sama menyediakan lima tema dan unggah/hapus logo aplikasi.

## Menjalankan aplikasi

Dari direktori proyek jalankan:

```bash
streamlit run app.py
```

Buka URL lokal yang ditampilkan Streamlit. Aplikasi memuat indeks FAISS lokal
tanpa memulai sinkronisasi otomatis. Setelah izin Google Drive tersedia, tekan
**LEBETKEUN KITAB** untuk memeriksa perubahan; setiap sesi memproses maksimal
10 file dan menyimpan progres agar dapat dilanjutkan secara manual. Jika batas
kuota Gemini sementara tercapai, aplikasi menunggu lalu mencoba ulang batch
embedding yang gagal (maksimal dua kali). Setiap batch chunk yang berhasil
langsung disimpan. Setelah kuota tersedia, tekan Lanjutkan muat; jika API key
diganti setelah sinkronisasi terhenti karena kuota, aplikasi otomatis
melanjutkan dari batch chunk terakhir yang belum tersimpan. Jika kuota tetap
habis atau waktu tunggu melebihi lima menit,
sinkronisasi dijeda dengan progres file sebelumnya tetap tersimpan.
Sumber yang sudah tersedia dapat dibaca lengkap per bagian dari panel pratinjau.
File `.doc` lama memerlukan program `antiword`; jika belum tersedia, sumber
tersebut ditandai gagal dan dapat dicoba ulang setelah dependensi dipasang atau
file disimpan sebagai `.docx`. Kolom chat mendukung pertanyaan tertulis atau
rekaman suara, serta lampiran hingga empat gambar. Rekaman suara ditranskripsikan
Gemini sebelum dipakai mencari dokumen; gambar dianalisis bersama pertanyaan dan
konteks dokumen yang relevan.

## Catatan

- Akun service account memerlukan akses baca ke folder Drive.
- Embedding, jawaban, rekaman suara, dan gambar yang dikirim ke chat diproses
  layanan Google Gemini; jangan kirim data yang tidak boleh diproses oleh layanan
  eksternal.
- Jawaban terkait hukum merupakan ringkasan dokumen, bukan nasihat hukum
  profesional.

## Backend FastAPI dan aplikasi Android Flet

Streamlit tetap tersedia sebagai aplikasi web. Untuk menjalankan backend mobile,
pasang dependensi API di server:

```bash
pip install -r requirements-api.txt
uvicorn backend_api:app --host 0.0.0.0 --port 8000
```

Konfigurasikan kredensial Firebase dan Google/Gemini pada server saja
(misalnya `FIREBASE_SERVICE_ACCOUNT`, `GOOGLE_API_KEY`,
`GOOGLE_API_KEY_INDEX`, `GOOGLE_API_KEY_ADMIN`,
`GOOGLE_DRIVE_FOLDER_ID`, `GOOGLE_DRIVE_SERVICE_ACCOUNT_JSON`,
`ADMIN_CODE_HASH`, `ADMIN_SESSION_SECRET`, dan `GUEST_CODE_HASH`). Jangan
menanam rahasia provider ke APK. Saat server dimulai, backend membaca index FAISS
yang telah tersedia; backend tidak membuat ulang embedding saat startup. Setelah
sinkronisasi Drive yang dimulai admin memperbarui index, backend memuat hasil
terbaru dari disk. Jika menggunakan alur OAuth Drive, simpan `credentials.json`
di root backend; file tersebut tetap berada di server dan tidak ikut APK.

Untuk menyiapkan klien, pasang dependensi terpisah yang ringan:

```bash
pip install -r requirements-mobile.txt
flet build apk
```

Atur URL FastAPI pada panel **Pengaturan** di aplikasi mobile. URL disimpan
secara lokal melalui Flet client storage; kredensial Firebase, Drive, dan Gemini
tetap berada pada server. Atur server yang dapat dijangkau perangkat (HTTPS
disarankan) sebelum menggunakan APK. Konfigurasi aplikasi Flet ada di
`pyproject.toml`; alur ini menyiapkan sumber dan konfigurasi build, bukan
men-deploy backend atau menerbitkan APK.
