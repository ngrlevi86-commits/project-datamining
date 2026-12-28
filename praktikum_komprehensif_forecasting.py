#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Project Akhir Data Mining Komprehensif 2 - Forecasting
Jalankan: python praktikum_komprehensif_forecasting.py

File input:
- perilaku_mahasiswa.csv : data historis untuk cleaning, clustering, asosiasi,
  serta pelatihan model.
- forcasting_mahasiswa.csv : data mahasiswa yang akan diprediksi.
"""
import os
import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
SEED = 42
HASIL = "hasil"
os.makedirs(HASIL, exist_ok=True)

# Nama kolom disesuaikan dengan dua CSV yang diberikan.
DATA_HISTORIS = "perilaku_mahasiswa.csv"
DATA_FORECAST = "forcasting_mahasiswa.csv"

def simpan(fig, nama):
    """Menyimpan grafik dan menutup figure agar pemakaian memori efisien."""
    fig.tight_layout()
    fig.savefig(os.path.join(HASIL, nama), dpi=150, bbox_inches="tight")
    plt.close(fig)

def bersihkan_label(df):
    """Menyeragamkan label kategori yang sering memiliki variasi penulisan."""
    df = df.copy()
    if "gender" in df:
        df["gender"] = (df["gender"].astype("string").str.strip().str.lower()
                        .replace({"pria": "Laki-laki", "l": "Laki-laki",
                                  "laki laki": "Laki-laki", "laki-laki": "Laki-laki",
                                  "p": "Perempuan", "wanita": "Perempuan",
                                  "perempuan": "Perempuan"}))
    if "prodi" in df:
        p = df["prodi"].astype("string").str.strip()
        mapping = {
            "si": "Sistem Informasi", "sistem informasi": "Sistem Informasi",
            "teknik info": "Teknik Informatika", "informatika": "Teknik Informatika",
            "teknik informatika": "Teknik Informatika",
            "manajemen": "Manajemen", "akuntansi": "Akuntansi"
        }
        df["prodi"] = p.str.lower().map(mapping).fillna(p.str.title())
    return df

def cleaning(df):
    print("\n========== TAHAP 1: ADVANCED DATA CLEANING ==========")
    df = df.copy()
    print("Ukuran awal:", df.shape)
    print("Kolom:", df.columns.tolist())
    print("\nTipe data:\n", df.dtypes)
    print("\nContoh 10 baris:\n", df.head(10).to_string(index=False))

    num_awal = df.select_dtypes(include=np.number).columns.tolist()
    fig, ax = plt.subplots(figsize=(12, 7))
    if num_awal:
        df[num_awal[:8]].hist(ax=ax if len(num_awal[:8]) == 1 else None)
        if len(num_awal[:8]) != 1:
            plt.tight_layout()
            plt.savefig(os.path.join(HASIL, "T01_eksplorasi.png"), dpi=150)
            plt.close()
        else:
            simpan(fig, "T01_eksplorasi.png")
    else:
        ax.text(.5, .5, "Tidak ada kolom numerik", ha="center")
        simpan(fig, "T01_eksplorasi.png")

    missing = pd.DataFrame({"jumlah": df.isna().sum(),
                            "persen": df.isna().mean().mul(100)})
    print("\nMissing per kolom:\n", missing.to_string())
    fig, ax = plt.subplots(figsize=(12, 5))
    missing["persen"].sort_values(ascending=False).plot(kind="bar", ax=ax)
    ax.set_title("Persentase Missing per Kolom")
    ax.set_ylabel("Persen")
    ax.tick_params(axis="x", rotation=70)
    simpan(fig, "T02_missing.png")

    drop_cols = missing.index[missing["persen"] > 90].tolist()
    if drop_cols:
        print("Kolom dengan missing >90% dihapus:", drop_cols)
        df = df.drop(columns=drop_cols)

    duplikat = int(df.duplicated().sum())
    print("Duplikat sebelum dihapus:", duplikat)
    df = df.drop_duplicates().copy()
    print("Duplikat sesudah dihapus:", int(df.duplicated().sum()))

    df = bersihkan_label(df)
    if "prodi" in df:
        fig, ax = plt.subplots(figsize=(10, 5))
        df["prodi"].value_counts(dropna=False).plot(kind="bar", ax=ax)
        ax.set_title("Distribusi Program Studi")
        ax.tick_params(axis="x", rotation=45)
        simpan(fig, "T03_prodi.png")

    # Ubah kolom yang seharusnya numerik menjadi angka; nilai tidak valid menjadi NaN.
    numerik_diharapkan = [
        "semester", "umur", "jam_belajar_per_hari", "jam_sosmed_per_hari",
        "jam_tidur_mlm", "jam_olahraga_minggu", "pct_kehadiran",
        "jml_tugas_smt", "jml_praktikum_smt", "kegiatan_organisasi",
        "akses_lms_minggu", "stress_level", "ipk_smt_lalu", "ipk",
        "lama_studi_tahun"
    ]
    for kol in numerik_diharapkan:
        if kol in df:
            df[kol] = pd.to_numeric(df[kol].astype(str).str.replace(",", ".", regex=False),
                                    errors="coerce")

    # IQR dipakai untuk menandai outlier; batas kewajaran tambahan menangani nilai mustahil.
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    fig, ax = plt.subplots(figsize=(13, 6))
    if numeric_cols:
        sns.boxplot(data=df[numeric_cols[:12]], ax=ax)
        ax.tick_params(axis="x", rotation=70)
    ax.set_title("Boxplot Sebelum Penanganan Outlier")
    simpan(fig, "T04_boxplot.png")

    for col in numeric_cols:
        s = df[col]
        q1, q3 = s.quantile(.25), s.quantile(.75)
        iqr = q3 - q1
        bawah, atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        # Nilai di luar IQR ditandai sebagai outlier, tetapi tidak otomatis dibuang.
        # Nilai yang mustahil secara domain diubah menjadi NaN.
        df.loc[(df[col] < bawah) | (df[col] > atas), col] = df.loc[
            (df[col] < bawah) | (df[col] > atas), col
        ]  # dipertahankan agar variasi data valid tidak hilang

    batas = {
        "semester": (1, 14), "umur": (16, 80),
        "jam_belajar_per_hari": (0, 24), "jam_sosmed_per_hari": (0, 24),
        "jam_tidur_mlm": (0, 24), "jam_olahraga_minggu": (0, 168),
        "pct_kehadiran": (0, 100), "jml_tugas_smt": (0, 1000),
        "jml_praktikum_smt": (0, 1000), "kegiatan_organisasi": (0, 100),
        "akses_lms_minggu": (0, 500), "stress_level": (1, 10),
        "ipk_smt_lalu": (0, 4), "ipk": (0, 4), "lama_studi_tahun": (2, 10)
    }
    for col, (lo, hi) in batas.items():
        if col in df:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan

    # Imputasi median untuk numerik dan modus untuk kategorikal.
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            med = df[col].median()
            df[col] = df[col].fillna(med if pd.notna(med) else 0)
        else:
            mode = df[col].mode(dropna=True)
            df[col] = df[col].fillna(mode.iloc[0] if len(mode) else "Tidak diketahui")

    print("Missing tersisa:", int(df.isna().sum().sum()))
    print("Duplikat tersisa:", int(df.duplicated().sum()))
    print("Ukuran data bersih:", df.shape)
    corr = df.select_dtypes(include=np.number).corr()
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Korelasi Variabel Numerik")
    simpan(fig, "T05_korelasi.png")
    df.to_csv(os.path.join(HASIL, "T06_data_bersih.csv"), index=False)
    return df

def fitur_perilaku(df):
    """Membentuk fitur perilaku; target dan identitas tidak ikut menjadi fitur."""
    kandidat = [c for c in [
        "gender", "prodi", "semester", "umur", "jam_belajar_per_hari",
        "jam_sosmed_per_hari", "jam_tidur_mlm", "jam_olahraga_minggu",
        "pct_kehadiran", "jml_tugas_smt", "jml_praktikum_smt",
        "kegiatan_organisasi", "akses_lms_minggu", "stress_level",
        "ipk_smt_lalu"
    ] if c in df.columns]
    return df[kandidat].copy()

def clustering(df):
    print("\n========== TAHAP 2: K-MEANS + ELBOW ==========")
    X = fitur_perilaku(df)
    X = pd.get_dummies(X, drop_first=False)
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    ks = list(range(2, min(10, len(df) - 1) + 1))
    wcss, sil = [], []
    # Silhouette dihitung pada sampel agar tetap efisien untuk dataset besar.
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(Z), min(3000, len(Z)), replace=False)
    for k in ks:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = km.fit_predict(Z)
        wcss.append(km.inertia_)
        sil.append(__import__("sklearn.metrics", fromlist=["silhouette_score"])
                   .silhouette_score(Z[idx], labels[idx]))
    k_opt = ks[int(np.argmax(sil))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(ks, wcss, marker="o"); axes[0].set_title("Elbow / WCSS"); axes[0].set_xlabel("k")
    axes[1].plot(ks, sil, marker="o"); axes[1].set_title("Silhouette Score"); axes[1].set_xlabel("k")
    simpan(fig, "T07_elbow.png")
    model = KMeans(n_clusters=k_opt, random_state=SEED, n_init=10)
    df = df.copy()
    df["klaster"] = model.fit_predict(Z)
    pca = PCA(n_components=2, random_state=SEED)
    xy = pca.fit_transform(Z)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=xy[:, 0], y=xy[:, 1], hue=df["klaster"], palette="tab10",
                    s=18, alpha=.65, ax=ax)
    ax.set_title(f"Visualisasi Klaster PCA (k={k_opt})")
    simpan(fig, "T08_klaster.png")
    ringkas = df.groupby("klaster").mean(numeric_only=True)
    ringkas.to_csv(os.path.join(HASIL, "T09_profil_klaster.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if "ipk" in df: sns.boxplot(data=df, x="klaster", y="ipk", ax=axes[0])
    if "lama_studi_tahun" in df: sns.boxplot(data=df, x="klaster", y="lama_studi_tahun", ax=axes[1])
    simpan(fig, "T10_klaster_ipk.png")
    print(f"k terpilih: {k_opt}; silhouette terbaik: {max(sil):.4f}")
    return df, k_opt

def asosiasi(df):
    print("\n========== TAHAP 3: APRIORI & FP-GROWTH ==========")
    try:
        from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
    except ImportError:
        raise SystemExit("Library mlxtend belum terpasang. Jalankan: pip install mlxtend")
    kolom = [c for c in ["jam_belajar_per_hari", "jam_sosmed_per_hari",
             "jam_tidur_mlm", "pct_kehadiran", "stress_level", "ipk",
             "lama_studi_tahun"] if c in df]
    transaksi = pd.DataFrame(index=df.index)
    for c in kolom:
        try:
            kategori = pd.qcut(df[c], q=3, labels=["Rendah", "Sedang", "Tinggi"],
                               duplicates="drop").astype(str)
        except Exception:
            kategori = pd.cut(df[c], bins=3, labels=["Rendah", "Sedang", "Tinggi"],
                              duplicates="drop").astype(str)
        transaksi = pd.concat([transaksi, pd.get_dummies(c + "=" + kategori)], axis=1)
    transaksi = transaksi.astype(bool)
    # Ambil sampel tetap untuk membatasi waktu proses pada data 51 ribu baris.
    if len(transaksi) > 12000:
        transaksi = transaksi.sample(12000, random_state=SEED)
    freq_a = apriori(transaksi, min_support=.10, use_colnames=True, low_memory=True)
    freq_f = fpgrowth(transaksi, min_support=.10, use_colnames=True)
    def buat_rules(freq):
        if freq.empty or freq["itemsets"].map(len).max() < 2:
            return pd.DataFrame()
        r = association_rules(freq, metric="lift", min_threshold=1.0)
        return r[r["confidence"] >= .55].sort_values("lift", ascending=False)
    ra, rf = buat_rules(freq_a), buat_rules(freq_f)
    ra.head(30).to_csv(os.path.join(HASIL, "T11_rules_apriori.csv"), index=False)
    rf.head(30).to_csv(os.path.join(HASIL, "T11_rules_fpgrowth.csv"), index=False)
    print(f"Apriori: {len(freq_a)} itemset, {len(ra)} aturan")
    print(f"FP-Growth: {len(freq_f)} itemset, {len(rf)} aturan")
    print("Jumlah itemset sama:", len(freq_a) == len(freq_f))
    top = ra.head(15).copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    if not top.empty:
        labels = top.apply(lambda x: str(list(x["antecedents"])) + " -> " + str(list(x["consequents"])), axis=1)
        ax.barh(labels[::-1], top["lift"].iloc[::-1])
    ax.set_title("15 Aturan Apriori Terbaik berdasarkan Lift")
    simpan(fig, "T12_top_rules.png")
    fig, ax = plt.subplots(figsize=(8, 5))
    if not ra.empty: ax.scatter(ra["support"], ra["confidence"], s=ra["lift"].clip(1, 8)*12, alpha=.5, label="Apriori")
    if not rf.empty: ax.scatter(rf["support"], rf["confidence"], s=rf["lift"].clip(1, 8)*12, alpha=.5, marker="x", label="FP-Growth")
    ax.set_xlabel("Support"); ax.set_ylabel("Confidence"); ax.set_title("Support vs Confidence (ukuran = Lift)")
    ax.legend()
    simpan(fig, "T13_support_conf.png")
    return ra, rf

def latih_prediksi(df):
    """Melatih tiga model dari data historis: IPK, lama studi, dan status."""
    print("\n========== TAHAP 4: PELATIHAN MODEL ==========")
    kol = ["gender", "prodi", "semester", "jam_belajar_per_hari",
           "jam_sosmed_per_hari", "jam_tidur_mlm", "pct_kehadiran"]
    kol = [c for c in kol if c in df]
    X = df[kol].copy()
    cat = [c for c in X if X[c].dtype == "object"]
    num = [c for c in X if c not in cat]
    prep = ColumnTransformer([
        ("kategori", OneHotEncoder(handle_unknown="ignore"), cat),
        ("angka", StandardScaler(), num)
    ])
    hasil_model = {}
    metrik = {}
    for target in ["ipk", "lama_studi_tahun"]:
        y = pd.to_numeric(df[target], errors="coerce")
        valid = y.notna()
        Xtr, Xte, ytr, yte = train_test_split(X.loc[valid], y.loc[valid],
                                               test_size=.30, random_state=SEED)
        pipe = Pipeline([("prep", prep),
                         ("model", RandomForestRegressor(n_estimators=150,
                                  random_state=SEED, n_jobs=-1, min_samples_leaf=2))])
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        rmse = float(np.sqrt(mean_squared_error(yte, pred)))
        metrik[target] = {"MAE": float(mean_absolute_error(yte, pred)),
                          "RMSE": rmse, "R2": float(r2_score(yte, pred))}
        hasil_model[target] = pipe
        print(target, metrik[target])
    # Model klasifikasi status kelulusan.
    y = df["status"].astype(str)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.30,
                                           random_state=SEED, stratify=y)
    clf = Pipeline([("prep", prep),
                    ("model", RandomForestClassifier(n_estimators=150,
                             random_state=SEED, n_jobs=-1, class_weight="balanced"))])
    clf.fit(Xtr, ytr)
    hasil_model["status"] = clf
    metrik["status"] = {"accuracy": float(accuracy_score(yte, clf.predict(Xte)))}
    print("status", metrik["status"])

    # Grafik aktual vs prediksi IPK dan lama studi.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, target in zip(axes, ["ipk", "lama_studi_tahun"]):
        y = df[target]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.30, random_state=SEED)
        pipe = hasil_model[target]
        p = pipe.predict(Xte)
        ax.scatter(yte, p, alpha=.4)
        batas = [min(yte.min(), p.min()), max(yte.max(), p.max())]
        ax.plot(batas, batas, "--")
        ax.set_title("Aktual vs Prediksi: " + target)
        ax.set_xlabel("Aktual"); ax.set_ylabel("Prediksi")
    simpan(fig, "T14_prediksi.png")

    # Feature importance untuk dua model regresi, nama fitur setelah one-hot.
    rows = []
    for target in ["ipk", "lama_studi_tahun"]:
        model = hasil_model[target].named_steps["model"]
        enc = hasil_model[target].named_steps["prep"]
        names = []
        if cat:
            names.extend(enc.named_transformers_["kategori"].get_feature_names_out(cat).tolist())
        names.extend(num)
        for name, imp in zip(names, model.feature_importances_):
            rows.append({"target": target, "fitur": name, "importance": imp})
    impdf = pd.DataFrame(rows)
    impdf.to_csv(os.path.join(HASIL, "T16_importance.csv"), index=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    top = impdf.groupby("fitur")["importance"].mean().sort_values().tail(15)
    top.plot(kind="barh", ax=ax)
    ax.set_title("Feature Importance Rata-rata")
    simpan(fig, "T15_feature_importance.png")
    return hasil_model, metrik, kol

def forecasting(model, kolom_model, path):
    print("\n========== PROJECT AKHIR: FORECASTING MAHASISWA ==========")
    baru = pd.read_csv(path)
    print("Data forecasting:", baru.shape)
    # Pemetaan fitur yang benar-benar tersedia pada kedua dataset.
    mapping_gender = {"L": "Laki-laki", "P": "Perempuan",
                      "l": "Laki-laki", "p": "Perempuan"}
    x = pd.DataFrame(index=baru.index)
    if "gender" in kolom_model:
        x["gender"] = baru["gender"].astype(str).map(mapping_gender).fillna(baru["gender"].astype(str))
    if "prodi" in kolom_model:
        p = baru["prodi"].astype(str).str.replace(r"^S1\\s+", "", regex=True)
        x["prodi"] = p.str.title()
        x["prodi"] = x["prodi"].replace({"Sistem Informasi": "Sistem Informasi",
                                         "Informatika": "Teknik Informatika"})
    if "semester" in kolom_model: x["semester"] = pd.to_numeric(baru["semester"], errors="coerce")
    if "jam_belajar_per_hari" in kolom_model:
        x["jam_belajar_per_hari"] = pd.to_numeric(baru["studi_jam_per_minggu"], errors="coerce") / 7
    if "jam_sosmed_per_hari" in kolom_model:
        x["jam_sosmed_per_hari"] = pd.to_numeric(baru["jam_sosmed_per_hari"], errors="coerce")
    if "jam_tidur_mlm" in kolom_model:
        x["jam_tidur_mlm"] = pd.to_numeric(baru["jam_tidur_per_malam"], errors="coerce")
    if "pct_kehadiran" in kolom_model:
        x["pct_kehadiran"] = pd.to_numeric(baru["tingkat_kehadiran_persen"], errors="coerce")
    # Isi nilai kosong dengan median dari data prediksi; kolom kategorikal dengan modus.
    for c in x:
        if x[c].isna().any():
            if pd.api.types.is_numeric_dtype(x[c]):
                x[c] = x[c].fillna(x[c].median())
            else:
                x[c] = x[c].fillna(x[c].mode().iloc[0])
    ipk = np.clip(model["ipk"].predict(x), 0, 4)
    tahun = np.clip(model["lama_studi_tahun"].predict(x), 2, 10)
    status = model["status"].predict(x)
    hasil = pd.DataFrame({
        "nim": baru["nim"],
        "ipk": np.round(ipk, 2),
        "lama_studi_semester": np.round(tahun * 2, 1),
        "lulus_tepat_waktu": np.where(status == "Tepat Waktu", "Ya", "Tidak")
    })
    hasil.to_csv(os.path.join(HASIL, "forecasting_hasil.csv"), index=False)
    print("\nHasil forecasting:\n", hasil.to_string(index=False))
    return hasil

def tulis_laporan(df, k, ra, rf, metrik):
    lines = [
        "LAPORAN KESIMPULAN PROJECT DATA MINING",
        "=====================================",
        f"Jumlah data bersih: {len(df)} baris dan {len(df.columns)} kolom.",
        f"Jumlah klaster K-Means terpilih: {k}.",
        f"Apriori: {len(ra)} aturan; FP-Growth: {len(rf)} aturan.",
        f"Jumlah aturan sama: {len(ra) == len(rf)}.",
        "",
        "Tiga aturan asosiasi Apriori terkuat:"
    ]
    if len(ra):
        for _, r in ra.head(3).iterrows():
            lines.append(f"{list(r['antecedents'])} -> {list(r['consequents'])}; lift={r['lift']:.4f}")
    else:
        lines.append("Tidak ditemukan aturan yang memenuhi ambang.")
    lines += ["", "Evaluasi model:"]
    for target, m in metrik.items():
        lines.append(f"{target}: " + ", ".join(f"{a}={b:.4f}" for a, b in m.items()))
    lines += [
        "",
        "Catatan interpretasi:",
        "Feature importance dan metrik model dapat dilihat pada file hasil.",
        "Prediksi project akhir menggunakan model yang dilatih dari data historis Praktikum 8.",
        "Fitur yang dipetakan adalah gender, prodi, semester, jam belajar, jam sosmed,",
        "jam tidur, dan kehadiran. Jam belajar per minggu dibagi tujuh untuk perkiraan",
        "jam belajar per hari. Hasil merupakan estimasi model, bukan kepastian akademik."
    ]
    with open("laporan_kesimpulan.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def main():
    if not os.path.exists(DATA_HISTORIS):
        raise FileNotFoundError(f"File {DATA_HISTORIS} tidak ditemukan di folder project.")
    if not os.path.exists(DATA_FORECAST):
        raise FileNotFoundError(f"File {DATA_FORECAST} tidak ditemukan di folder project.")
    data = pd.read_csv(DATA_HISTORIS)
    data = cleaning(data)
    data, k = clustering(data)
    ra, rf = asosiasi(data)
    model, metrik, kolom = latih_prediksi(data)
    forecasting(model, kolom, DATA_FORECAST)
    tulis_laporan(data, k, ra, rf, metrik)
    print("\nSELESAI. Periksa folder 'hasil' dan laporan_kesimpulan.txt.")

if __name__ == "__main__":
    main()
