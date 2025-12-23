import cv2                          # OpenCV kütüphanesi (görüntü işleme)
import numpy as np                  # Sayısal işlemler için NumPy
import matplotlib.pyplot as plt     # Grafik ve görselleştirme
import os                           # Dosya ve klasör işlemleri

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Çalışan dosyanın dizini
IMAGE_FOLDER = os.path.join(BASE_DIR, "images")        # images klasörünün yolu
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")  # Geçerli uzantılar

if not os.path.exists(IMAGE_FOLDER):        # images klasörü var mı kontrolü
    print("❌ images klasörü bulunamadı!")   # Yoksa uyarı ver
    exit()                                  # Programdan çık

image_files = [                             # Klasördeki resimleri listele
    f for f in os.listdir(IMAGE_FOLDER)     # images klasöründeki dosyalar
    if f.lower().endswith(VALID_EXTENSIONS) # Geçerli uzantıları filtrele
]

if not image_files:                         # Hiç resim yoksa
    print("❌ images klasöründe resim yok!") # Uyarı ver
    exit()                                  # Programdan çık

print(f"📁 Toplam {len(image_files)} adet resim bulundu.\n")  # Resim sayısını yazdır

for idx, image_name in enumerate(image_files, start=1):  # Resimleri sırayla işle

    image_path = os.path.join(IMAGE_FOLDER, image_name)  # Resmin tam dosya yolu
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE) # Resmi gri seviye oku

    if image is None:                    # Resim okunamazsa
        continue                         # Bu resmi atla

    h, w = image.shape                  # Görüntünün yüksekliği ve genişliği
    total_pixels = h * w                # Toplam piksel sayısı

    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).flatten()  # Histogram
    hist = hist / hist.sum()             # Histogramı normalize et
    x = np.arange(256)                   # 0–255 arası x ekseni

    sp_count = 0                         # Salt & Pepper piksel sayacı

    for y in range(1, h - 1):            # Kenarlar hariç satırları gez
        for x0 in range(1, w - 1):       # Kenarlar hariç sütunları gez
            p = int(image[y, x0])        # Piksel değerini al
            if p <= 5 or p >= 250:       # Çok siyah veya çok beyaz mı
                neighbors = image[y-1:y+2, x0-1:x0+2].astype(np.int16)  # 3x3 komşuluk
                if np.mean(np.abs(neighbors - p)) > 40:  # Komşularla fark büyük mü
                    sp_count += 1        # Gürültülü piksel say

    sp_ratio = sp_count / total_pixels   # Salt & Pepper oranı

    blurred = cv2.GaussianBlur(image, (5, 5), 0)  # Gaussian bulanıklaştırma
    diff_mean = np.mean(                 # Ortalama fark hesapla
        np.abs(image.astype(np.float32) - blurred.astype(np.float32))
    )

    if sp_ratio > 0.002:                 # Salt & Pepper baskın mı
        noise_type = "Salt & Pepper"     # Gürültü türü
        filtered = cv2.medianBlur(image, 3)  # Median filtre uygula
    elif diff_mean > 4:                  # Gaussian baskın mı
        noise_type = "Gaussian (Film Grain)"  # Gürültü türü
        filtered = cv2.fastNlMeansDenoising(image, None, 7, 7, 21)  # NLM filtre
    else:                                # Belirgin gürültü yoksa
        noise_type = "Düşük / Yok"       # Gürültü türü
        filtered = image.copy()          # Görüntüyü aynen kullan

    structure = cv2.GaussianBlur(image, (3, 3), 0)  # Yapısal bileşen
    noise_map = cv2.absdiff(image, structure)       # Gürültü bileşeni
    noise_map = cv2.normalize(noise_map, None, 0, 255, cv2.NORM_MINMAX)  # Normalize et

    plt.figure(figsize=(15, 8))           # Grafik penceresi boyutu

    plt.subplot(2, 3, 1)                  # 1. panel
    plt.imshow(image, cmap="gray")        # Orijinal görüntü
    plt.title("Orijinal")                 # Başlık
    plt.axis("off")                       # Eksenleri kapat

    plt.subplot(2, 3, 2)                  # 2. panel
    plt.imshow(filtered, cmap="gray")     # Filtrelenmiş görüntü
    plt.title("Filtrelenmiş")             # Başlık
    plt.axis("off")                       # Eksenleri kapat

    plt.subplot(2, 3, 3)                  # 3. panel
    plt.imshow(noise_map, cmap="hot")     # Gürültü haritası
    plt.title("Gürültü Haritası")         # Başlık
    plt.axis("off")                       # Eksenleri kapat

    plt.subplot(2, 3, 4)                  # 4. panel
    plt.fill_between(x, hist, color="gray", alpha=0.7)  # Histogram çiz
    plt.fill_between(x[:6], hist[:6], color="red", alpha=0.8, label="Pepper (0–5)")  # Pepper
    plt.fill_between(x[250:], hist[250:], color="red", alpha=0.8, label="Salt (250–255)")  # Salt
    plt.title("Histogram")                # Başlık
    plt.xlabel("Piksel Değeri")           # X etiketi
    plt.ylabel("Oran")                    # Y etiketi
    plt.grid(alpha=0.3)                   # Izgara
    plt.legend(fontsize=8)                # Açıklama

    plt.subplot(2, 3, 5)                  # 5. panel
    plt.imshow(cv2.Canny(image, 100, 200), cmap="gray")  # Kenarlar (önce)
    plt.title("Kenarlar (Önce)")          # Başlık
    plt.axis("off")                       # Eksenleri kapat

    plt.subplot(2, 3, 6)                  # 6. panel
    plt.imshow(cv2.Canny(filtered, 100, 200), cmap="gray")  # Kenarlar (sonra)
    plt.title("Kenarlar (Sonra)")         # Başlık
    plt.axis("off")                       # Eksenleri kapat

    plt.tight_layout()                    # Düzeni sıkıştır
    plt.show()                            # Grafikleri göster

    print(f"🔹 [{idx}] {image_name}")     # Resim adı
    print("   Gürültü Türü :", noise_type)  # Gürültü türü
    print("   S&P Oranı    :", round(sp_ratio, 4))  # S&P oranı
    print("   Gaussian F.  :", round(diff_mean, 2)) # Gaussian fark
    print("-" * 50)                       # Ayraç
