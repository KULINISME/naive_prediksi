# Lokasi: prediksi/urls.py

from django.urls import path
from . import views  # Ini benar, karena dia memanggil views.py di folder 'prediksi'

urlpatterns = [
    # Jika user mengakses /prediksi/, jalankan fungsi kalkulator_naive_bayes
    path('', views.kalkulator_naive_bayes, name='halaman_prediksi'),
]