# Lokasi: jantung_project/urls.py (atau jantung_project/jantung_project/urls.py)

from django.contrib import admin
from django.urls import path, include  # Pastikan include ada di sini

urlpatterns = [
    path('admin/', admin.site.urls),
    # Kita arahkan /prediksi/ ke urls.py milik aplikasi 'prediksi'
    path('prediksi/', include('prediksi.urls')), 
]