"""
OpenCV renk maskesi ödevi
- Görüntüyü HSV'ye çevirir
- Kaydırma çubuklarıyla (trackbar) renk aralığını ayarlamayı sağlar
- Maskeyi ve maskelenmiş sonucu gösterir
- Bulunan en büyük renkli alanın merkezini işaretler (hat takibinde kullanılacak kısım)

Kullanım:
    python maske.py            -> bilgisayarın kamerasıyla çalışır
    python maske.py resim.jpg  -> verilen fotoğraf üzerinde çalışır
Çıkmak için 'q' tuşuna basılır.
"""

import sys
import cv2
import numpy as np


def bos(x):
    pass


# Renk aralığını ayarlamak için pencere ve kaydırma çubukları
cv2.namedWindow("Ayarlar")
cv2.createTrackbar("H min", "Ayarlar", 0, 179, bos)
cv2.createTrackbar("H max", "Ayarlar", 179, 179, bos)
cv2.createTrackbar("S min", "Ayarlar", 100, 255, bos)
cv2.createTrackbar("S max", "Ayarlar", 255, 255, bos)
cv2.createTrackbar("V min", "Ayarlar", 50, 255, bos)
cv2.createTrackbar("V max", "Ayarlar", 255, 255, bos)

# Kaynak: fotoğraf verildiyse onu, verilmediyse kamerayı kullan
resim = None
kamera = None
if len(sys.argv) > 1:
    resim = cv2.imread(sys.argv[1])
    if resim is None:
        print("Resim açılamadı:", sys.argv[1])
        sys.exit(1)
else:
    kamera = cv2.VideoCapture(0)

while True:
    if resim is not None:
        kare = resim.copy()
    else:
        ok, kare = kamera.read()
        if not ok:
            print("Kameradan görüntü alınamadı")
            break

    kare = cv2.resize(kare, (640, 480))
    bulanik = cv2.GaussianBlur(kare, (5, 5), 0)          # gürültüyü azalt
    hsv = cv2.cvtColor(bulanik, cv2.COLOR_BGR2HSV)

    alt = np.array([cv2.getTrackbarPos("H min", "Ayarlar"),
                    cv2.getTrackbarPos("S min", "Ayarlar"),
                    cv2.getTrackbarPos("V min", "Ayarlar")])
    ust = np.array([cv2.getTrackbarPos("H max", "Ayarlar"),
                    cv2.getTrackbarPos("S max", "Ayarlar"),
                    cv2.getTrackbarPos("V max", "Ayarlar")])

    maske = cv2.inRange(hsv, alt, ust)

    # Küçük beyaz noktaları temizle, boşlukları doldur
    cekirdek = np.ones((5, 5), np.uint8)
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek)

    sonuc = cv2.bitwise_and(kare, kare, mask=maske)

    # En büyük renkli alanı bul ve merkezini işaretle
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if konturlar:
        en_buyuk = max(konturlar, key=cv2.contourArea)
        if cv2.contourArea(en_buyuk) > 500:
            x, y, w, h = cv2.boundingRect(en_buyuk)
            cv2.rectangle(kare, (x, y), (x + w, y + h), (0, 255, 0), 2)
            M = cv2.moments(en_buyuk)
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            cv2.circle(kare, (cx, cy), 6, (0, 0, 255), -1)
            # Görüntü merkezine göre sapma: hat takibinde aracı sağa/sola yönlendirmek için
            sapma = cx - kare.shape[1] // 2
            cv2.putText(kare, f"sapma: {sapma}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Orijinal", kare)
    cv2.imshow("Maske", maske)
    cv2.imshow("Sonuc", sonuc)

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

if kamera is not None:
    kamera.release()
cv2.destroyAllWindows()
