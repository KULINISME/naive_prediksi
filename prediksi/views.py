from django.shortcuts import render
import pandas as pd
import numpy as np
import os
from django.conf import settings

def kalkulator_naive_bayes(request):
    context = {}

    if request.method == 'POST':
        # 1. Ambil Data Pasien dari Form
        pasien = {
            'age':      float(request.POST.get('age', 0)),
            'sex':      float(request.POST.get('sex', 0)),
            'cp':       float(request.POST.get('cp', 0)),
            'trestbps': float(request.POST.get('trestbps', 0)),
            'chol':     float(request.POST.get('chol', 0)),
            'fbs':      float(request.POST.get('fbs', 0)),
            'restecg':  float(request.POST.get('restecg', 0)),
            'thalach':  float(request.POST.get('thalach', 0)),
            'exang':    float(request.POST.get('exang', 0)),
            'oldpeak':  float(request.POST.get('oldpeak', 0)),
            'slope':    float(request.POST.get('slope', 0)),
            'ca':       float(request.POST.get('ca', 0)),
            'thal':     float(request.POST.get('thal', 0)),
        }

        # 2. Baca File Excel
        file_path = os.path.join(settings.BASE_DIR, 'dataset_naive.xlsx')
        df_train  = pd.read_excel(file_path)

        target   = 'target'
        cat_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
        num_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

        log_perhitungan = []

        # 3. Hitung Prior (dalam log)
        total_data = len(df_train)
        df_1 = df_train[df_train[target] == 1]
        df_0 = df_train[df_train[target] == 0]

        prior_1 = len(df_1) / total_data
        prior_0 = len(df_0) / total_data

        # ── Gunakan log agar tidak underflow ──
        log_prob_1 = np.log(prior_1)
        log_prob_0 = np.log(prior_0)

        log_perhitungan.append(f"Membaca {total_data} data pasien dari Excel...")
        log_perhitungan.append(f"-> Prior Target 1 (Sakit): {len(df_1)}/{total_data} = {prior_1:.4f}")
        log_perhitungan.append(f"-> Prior Target 0 (Sehat): {len(df_0)}/{total_data} = {prior_0:.4f}")
        log_perhitungan.append("==================================================")
        log_perhitungan.append("MENGHITUNG LIKELIHOOD PER VARIABEL:")

        # 4. Variabel Kategorikal — Laplace smoothing k=1
        for col in cat_cols:
            val = pasien[col]
            n_vals = df_train[col].nunique()   # jumlah nilai unik untuk smoothing

            c1 = len(df_1[df_1[col] == val])
            c0 = len(df_0[df_0[col] == val])

            # Laplace smoothing: (count + 1) / (total + n_nilai_unik)
            p1 = (c1 + 1) / (len(df_1) + n_vals)
            p0 = (c0 + 1) / (len(df_0) + n_vals)

            log_prob_1 += np.log(p1)
            log_prob_0 += np.log(p0)

            log_perhitungan.append(
                f"[{col}={val}] (Kategorikal) "
                f"-> P(Sakit): ({c1}+1)/({len(df_1)}+{n_vals}) = {p1:.4f} "
                f"| P(Sehat): ({c0}+1)/({len(df_0)}+{n_vals}) = {p0:.4f}"
            )

        # 5. Variabel Numerik — Gaussian
        for col in num_cols:
            val = pasien[col]

            mean1 = df_1[col].mean();  std1 = df_1[col].std(ddof=1)
            mean0 = df_0[col].mean();  std0 = df_0[col].std(ddof=1)

            # Hindari std = 0
            std1 = max(std1, 1e-9)
            std0 = max(std0, 1e-9)

            pdf1 = (1 / (np.sqrt(2 * np.pi) * std1)) * np.exp(-((val - mean1)**2) / (2 * std1**2))
            pdf0 = (1 / (np.sqrt(2 * np.pi) * std0)) * np.exp(-((val - mean0)**2) / (2 * std0**2))

            # Hindari log(0)
            pdf1 = max(pdf1, 1e-300)
            pdf0 = max(pdf0, 1e-300)

            log_prob_1 += np.log(pdf1)
            log_prob_0 += np.log(pdf0)

            log_perhitungan.append(
                f"[{col}={val}] (Numerik Gaussian) "
                f"-> P(Sakit): {pdf1:.4f} (μ={mean1:.2f}, σ={std1:.2f}) "
                f"| P(Sehat): {pdf0:.4f} (μ={mean0:.2f}, σ={std0:.2f})"
            )

        # 6. Posterior — konversi log ke probabilitas (softmax 2 kelas)
        log_perhitungan.append("==================================================")
        log_perhitungan.append("MENGHITUNG POSTERIOR (SKOR AKHIR):")
        log_perhitungan.append(f"-> Log-Skor Target 1 (Sakit): {log_prob_1:.4f}")
        log_perhitungan.append(f"-> Log-Skor Target 0 (Sehat): {log_prob_0:.4f}")

        # Softmax numerically stable
        max_log = max(log_prob_1, log_prob_0)
        exp1 = np.exp(log_prob_1 - max_log)
        exp0 = np.exp(log_prob_0 - max_log)
        prob_sakit = exp1 / (exp1 + exp0) * 100   # dalam persen
        prob_sehat = exp0 / (exp1 + exp0) * 100

        log_perhitungan.append(f"-> Probabilitas Sakit : {prob_sakit:.2f}%")
        log_perhitungan.append(f"-> Probabilitas Sehat : {prob_sehat:.2f}%")

        prediksi = 1 if log_prob_1 > log_prob_0 else 0

        context = {
            'log_perhitungan': log_perhitungan,
            'hasil_prediksi':  prediksi,
            'prob_sakit':      round(prob_sakit, 2),
            'prob_sehat':      round(prob_sehat, 2),
        }

    return render(request, 'prediksi.html', context)