PROJECT AKHIR DATA MINING - FORECASTING

Isi folder:
- praktikum_komprehensif_forecasting.py : skrip utama
- perilaku_mahasiswa.csv                : data historis Praktikum 8
- forcasting_mahasiswa.csv              : data yang akan diprediksi
- requirements.txt                      : daftar library

Cara menjalankan di VS Code / terminal:
1. Pastikan Python 3 sudah terpasang.
2. Buka terminal di folder project ini.
3. Install library:
   pip install -r requirements.txt
4. Jalankan:
   python praktikum_komprehensif_forecasting.py

Output:
- Folder hasil/ berisi grafik, CSV data bersih, aturan asosiasi,
  evaluasi feature importance, dan forecasting_hasil.csv.
- laporan_kesimpulan.txt

Catatan:
Model forecasting dilatih menggunakan data historis perilaku_mahasiswa.csv.
Data forcasting_mahasiswa.csv hanya memiliki lima baris dan tidak memiliki
kolom target IPK/lama studi/status, sehingga hasilnya merupakan prediksi model,
bukan nilai aktual.
