# Hareketli Platforma İniş — Literatür ve Açık Kaynak Örnekleri (2026-11-08)

> Amaç: Aynı problemi çözen gerçek projeler nasıl yapmış, hangi algoritmaları kullanmış, bizim
> tasarımımız nerede ayrışıyor? Bilgiler kaynakların kendisinden okundu. (²) = ikincil kaynaktan,
> orijinal metinle doğrulanamadı.

## 1. Karşılaştırma tablosu

| Çalışma | Platform hızı | Algı | Kestirim (hedef modeli) | Kontrol | Tag kaybı | Alçalma kararı | Sonuç |
|---|---|---|---|---|---|---|---|
| **Borowczyk vd. 2017** (Polytechnique Montréal) | 50 km/h'e kadar (araba) | 30 cm AprilTag; **gimbal'lı kamera** (uzak) + **176° fisheye sabit** alt kamera (yakın); araçta telefon GPS+IMU | KF 100 Hz, beyaz-gürültü ivmeli 2. derece kinematik (p,v,a) | Yaklaşma: **Orantılı Seyrüsefer (PN)**; terminal: PID (bağıl hız terimli) | KF tahminiyle köprüleme | "Pad üstünde stabil olunca" sabit hızla in, 0.2 m'de motor kes | 30/40/50 km/h başarılı (deneme sayısı yok) |
| **Falanga vd. 2017** (UZH RPG) | 1.5 m/s (²) | Tag + ayrı VIO kamerası, yalnız on-board (²) | EKF, holonomik olmayan araç modeli (²) | Min-jerk yörünge, doğrusal olmayan kontrolcü (²) | EKF tahmini (²) | Durum makinesi: kalkış → keşif → takip → iniş (²) | Gerçek uçuş (²) |
| **Keipour vd. 2022** (CMU AirLab, MBZIRC) | 15 km/h | Gimbal'lı mono kamera, elips dedektörü + 3 lazer altimetre | Araç hızı önceki tespitlerden, düz gidiş varsayımı | **IBVS**, gövde HIZ komutu, **açık hız ileri-beslemesi** `v_ff = araç hızı` | Son hız komutuyla 30–70 ms "kör" devam | Lazer yükseklik düşüşü → hızlı in + motor kes | **19/22** dış ortam, 17/19 iç ortam |
| **Beul vd. 2019** (NimbRo, MBZIRC 2017 şampiyonu) | 15 km/h | Ön kamera + **195° fisheye** alt kamera, 40 fps | Sabit-hız modeli (yalnız konum ölçümü) | Zaman-optimal 3. derece yörünge, MPC olarak 50 Hz; kesişme noktası hedef hızından | **Alçalmayı iptal et, arama noktasından baştan başla** | Durum makinesi; **60° görüş konisi**, yaw hatası < 20°, mesafeye göre alçalma hızı; ayak anahtarıyla temas | 2/2 yapılan deneme (24 takımdan 9'u inebildi) |
| **Báča vd. 2019** (CTU-MRS, MBZIRC) | ~15 km/h | Mono kamera | Doğrusal olmayan araç modeliyle gelecek tahmini | Yörünge planlama + takip | — | Takip ederken in, **mıknatıslı ayaklarla** tutun | Yarışmada en hızlı iniş, 3 başarılı |
| **Goldschmid & Ahmad 2024** (RL, kod açık) | 0.4–1.6 m/s | **Kamera yok, Vicon** (temiz durum) | Yok (gerçek durum + filtre) | **Tablo Double Q-learning**, ayrık eğim aksiyonu; sabit −0.1 m/s alçalma | — | Sürekli alçalma | Sim %85–99; gerçek: **RL %79 vs PI %86** (0.4 m/s) — RL PI'yi geçemedi |
| **PX4 precland** (endüstri standardı) | — | IR-LOCK / companion (`LANDING_TARGET`) | `landing_target_estimator` (KF) | Konum/hız setpoint | `PLD_BTOUT` sonrası `PLD_SRCH_ALT`'e tırman, `PLD_MAX_SRCH` deneme | **Durum makinesi:** yatay yaklaş (`PLD_HACC_RAD`=0.2 m'ye kadar irtifa tut) → alçal → son yaklaşma | Üretim yazılımı |

## 2. Ortak dersler

1. **Hedef hızı HER başarılı sistemde kontrolün içinde.** Açık ileri-besleme (Keipour), sabit-hız
   kesişme noktası (NimbRo), bağıl hız terimi (Borowczyk), hız komut arayüzü (PX4 tabanlı depolar).
   **Bizim sistem PID'ye hedef hızı sıfır veriyordu, bu açıdan istisnaydı.** → Adım 2 (velocity
   feed-forward) literatürle birebir uyumlu ve en yüksek öncelik.
2. **Kestirim modelleri basit:** KF + sabit hız / beyaz-gürültü ivme. Tag kaybında tahminle köprüleme
   standart. Bizim IMM bunların çoğundan zengin; sorun model değil, kullanım (hız eşleme).
3. **Kamera: yakında sabit, çok geniş açılı (176–195° fisheye).** Gimbal yalnız uzak takip için
   (Borowczyk, Keipour) kullanılmış. Bizim sabit 120° gerçekçi; gerçek sistemler terminalde daha da
   geniş açı kullanıyor.
4. **İniş seviyesinde durum makinesi STANDART uygulama** (NimbRo, Falanga², PX4). Kayıpta alçalmayı
   iptal edip aramaya dönmek yaygın. → Faz 7'deki supervisor fikri doğruydu; sorun bağlantı hatasıydı.
   Sürekli kapı (Adım 4) bunun yumuşak bir varyantı; ikisi de savunulabilir.
5. **Alçalma kapısı geometrik:** Görüş konisi (60°), yatay yarıçap (PX4 0.2 m), mesafeye göre
   alçalma hızı. → Adım 4'teki hız/konum kapısıyla aynı fikir.
6. **Temas anı "commit" edilir:** Son santimlerde kör devam (30–70 ms), motor kesme (0.2 m'de),
   mıknatıs, ayak anahtarı. Son anda kaçınmak yerine kararlı biçimde oturmak.
7. **Füzyon:** Algı tek başına bırakılmıyor. Araç GPS'i (Borowczyk), lazer altimetre (Keipour,
   NimbRo), VIO (Falanga²).
8. **RL:** Gerçek uçuşta başarıyı taşıyan sistemlerin hiçbiri uçtan uca RL değil. Tek açık RL
   çalışması temiz durumla (Vicon) çalışıyor ve gerçek uçuşta PI'yi geçemiyor. → Bizim "klasik omurga +
   sınırlı residual + güvenlik katmanı" seçimimiz literatürle uyumlu.

## 3. Bizim projeye çıkarımlar
- Adım 2 (hız ileri-besleme) ve Adım 3 (durum-tabanlı t_go ≈ NimbRo'nun kesişme/zaman-optimal
  mantığı) doğrudan literatür pratiği → **minimal planı doğruluyor.**
- Borowczyk de füze güdümü (PN) kullanmış → ZEM/ZEV seçimimizin güçlü bir referansı.
- Faz 8 (PX4) için `PLD_*` parametreleri, durum makinemizin birebir karşılığı.
- Dalgalı güverte (heave) için güncel çalışmalar MPC + dalga tahmini yönünde:
  Procházka vd. 2024 (CTU, tekneye MPC ile iniş), Stephenson vd. 2025 ("A time and place to land",
  öğrenme tabanlı dağıtık MPC), etki-farkında MPC (arXiv 2604.21078). İleri çalışma adayı.

## 4. Kodu açık depolar (Faz 8 / referans)
- [robot-perception-group/rl_multi_rotor_landing](https://github.com/robot-perception-group/rl_multi_rotor_landing): RL (tablo Q) + kaskad PI taban, ROS/Gazebo
- [Sunchanghao/ar_track_w_Kalman](https://github.com/Sunchanghao/ar_track_w_Kalman): PX4 + apriltag_ros + sabit-hız KF + hız komutu (iniş yok, takip); kaynak: mzahana/mavros_apriltag_tracking
- [regatte/aruco_tracker_ros2_drones](https://github.com/regatte/aruco_tracker_ros2_drones): PX4 + ROS 2 + Gazebo hassas iniş (KF + PID)
- [skp-1997/landing_on_moving_rover](https://github.com/skp-1997/landing_on_moving_rover): apriltag_ros + hareketli rover, PX4 Docker ortamı
- Keipour vd.: kod ve videolar proje sayfasında (theairlab.org/landing-on-vehicle) — GitHub bağlantısı doğrulanmadı

## Kaynaklar
- Borowczyk vd.: https://arxiv.org/abs/1611.07329
- Falanga vd. (SSRR 2017): https://rpg.ifi.uzh.ch/docs/SSRR17_Falanga.pdf
- Keipour vd. (Sensors 2022): https://arxiv.org/abs/2104.01272
- Beul vd. (NimbRo, JFR 2019): https://arxiv.org/abs/1811.05471
- Báča vd. (JFR 2019): https://doi.org/10.1002/rob.21858
- Goldschmid & Ahmad (Auton. Robots 2024): https://arxiv.org/abs/2302.13192
- PX4 Precision Landing: https://docs.px4.io/main/en/advanced_features/precland.html
- Etki-farkında MPC (heaving platform): https://arxiv.org/abs/2604.21078
- MPC ile USV'ye iniş: https://arxiv.org/abs/2412.07332
