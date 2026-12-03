# Faz 8 — PX4 SITL + Gazebo'da İniş (Sim-to-Sim) — SONUÇ

**Tarih:** 2026-12-03 (Adım A 2026-11-09'da başladı)
**Soru:** PyBullet'te eğitilip doğrulanan iniş sistemi gerçek bir otopilot yazılımında (PX4) ve farklı bir simülatörde
(Gazebo) ne kadar çalışıyor? Fark nereden geliyor?
**Taşınan sistem (Faz 7):**
- Gövdeye sabit kamera + AprilTag.
- IMM-EKF (kamera).
- "Önce hizalan, sonra in" kapısı.
- ZEM/ZEV güdüm.
- **faz7_res** RL residual (±5 cm hedef kaydırma).

Gazebo'da hiç yeniden eğitim yapılmadı; ağırlıklar numpy'ye aktarılıp olduğu gibi kullanıldı.
**Ortam:** Windows 11 + WSL2 Ubuntu 24.04, PX4 v1.17.0 SITL, Gazebo Harmonic, ROS 2 Jazzy, Micro XRCE-DDS.

---

## 0. Özet
30 eşli senaryoda (her senaryo RL kapalı ve RL açık olarak iki kez uçuldu) **RL açık sistem %73** başarı verdi.
PyBullet'teki sonuç %81'di. Güven aralıkları örtüşüyor: Gazebo'da 56–86%, PyBullet'te ~72–88%.
**RL'siz klasik yapı ise %52'den %20'ye düştü.** Eşli karşılaştırmada RL **16 senaryoyu kurtardı, hiçbirini bozmadı.**

Klasik yapının kayıplarının çoğu "çöküş" değil. Dron pad'in 5–9 cm üstünde asılı kalıyor ve 5 cm başarı eşiğini
kaçırıyor. Eşik 10 cm alınırsa klasik 20/29'a çıkıyor.

Sistemi taşırken PyBullet'te görünmeyen iki sim-to-sim farkı ortaya çıktı:
1. **PX4 konum kontrolcüsü**, güdümün kısa "havuç" hedefine çok yumuşak tepki veriyor. Hız ileri beslemesi
   eklenmeden dron 0.2 m/s'lik platformu yakalayamadı.
2. **Kamera dronun kendi gövdesini (bacak ve kol) görüyordu**, ve bu gövde etiketi kapatıyordu. Bu düzeltilince RL'in
   başarısı %60'tan %73'e çıktı.

---

## 1. Ne taşındı, nasıl doğrulandı
| Parça | Gazebo/PX4 karşılığı | Doğrulama |
|---|---|---|
| Politika (SB3 + VecNormalize) | `px4_bridge/policy_np.py` (saf numpy) | B3: 1000 gözlemde fark < 1e-5 |
| Gözlem vektörü (63 sayı) | `px4_bridge/obs_builder.py` + `frames.py` (NED/FRD ↔ ENU/FLU) | B4: PyBullet bölümü yeniden oynatıldı, fark < 1e-4. Bu test, PyBullet env'in aksiyon tamponunu `reset()`'te sıfırlamadığını da ortaya çıkardı (aşağıdaki not) |
| Algı (`tag_pose`) | Aynı kod; Gazebo kamerası 480×480, 120° (PyBullet'le eşlendi) | C: sabit kameralarla yatay hata en çok 1.1 cm, pad yönü 0° |
| IMM + kapı + güdüm + RL | `px4_bridge/landing_node.py` (ROS 2, 30 Hz) | D: statik pad'de RL kapalı ve açık başarılı iniş |
| Platform | Kendi `inis_platform` modelimiz (1×1 m kutu, 0.6 m pad, `VelocityControl`) | E: 0–0.3 m/s |

PyBullet'le aynı tutulan noktalar:
- **Referans noktası:** Dronun konumu ayak hizasından alınıyor.
- **Orijin:** PyBullet'in koordinat orijini, başlangıçta kamerayla ölçülen pad'den kuruluyor.
- **Bölüm sonu ve başarı:** Gazebo'nun gerçek konumlarıyla hesaplanıyor, PyBullet env'deki gibi:
  pad'e göre yükseklik < 5 cm, yatay < 0.3 m, bağıl hız < 0.5 m/s, süre 12 s.

## 2. Sim-to-sim sonucu (Adım F)
Ayrıntılar:
- **Betik:** `px4_bridge/run_batch.py`. Her uçuşta PX4 ve Gazebo penceresiz olarak sıfırdan başlatılıyor.
- **Senaryolar:** Seed 100–129, her biri RL kapalı ve RL açık olarak.
- **Başlangıç:** Pad'e göre ±0.5 m yatay ofset, 0.55–0.95 m yükseklik.
- **Platform:** Sabit hız 0–0.3 m/s, rastgele yön.
- **Veri:** `reports/faz8_f/f_ana2/episodes_birlesik.csv`. Askıdaki bir süreç yüzünden çıkan 7 zaman aşımı
  `f_ana2_ek`'te tekrar koşuldu (§4).

| Konfig | PyBullet (Faz 7) | Gazebo + PX4 (Faz 8) | %95 GA (Wilson) |
|---|---|---|---|
| Klasik (residual = 0), kapı açık | 52% | 6/30 = **20%** | 10–37% |
| **faz7_res**, kapı açık | **81%** | 22/30 = **73%** | 56–86% |

RL açık satırında 1 uçuş ZAMAN_ASIMI (altyapı, §4); o uçuş hariç tutulursa 22/29 = %76.

**Eşli karşılaştırma (29 senaryo):**

| | Sayı |
|---|---|
| RL kurtardı (klasik ✘, RL ✔) | **16** |
| RL bozdu (klasik ✔, RL ✘) | **0** |
| İkisi de başarılı | 6 |
| İkisi de başarısız | 7 |

**Başarı eşiğine göre** (yatay < 0.3 m, yükseklik eşiği değişiyor):

| Eşik | Klasik | RL |
|---|---|---|
| 5 cm | 6/29 | 22/29 |
| 7 cm | 14/29 | 25/29 |
| 10 cm | 20/29 | 26/29 |

**Platform hızına göre:**

| Platform hızı | Klasik | RL |
|---|---|---|
| < 0.1 m/s | 3/10 | **10/10** |
| 0.1–0.2 m/s | 1/11 | 8/11 |
| ≥ 0.2 m/s | 2/8 | 4/8 |

**Başarılı inişlerde medyan süre:** RL 8.7 s, klasik 11.7 s.

**Karşılaştırmanın sınırları:**
- **Platform hareketi:** Gazebo'da platform sabit hızla gidiyor. PyBullet'te ise sürüklenme + salınım + heave vardı;
  bu yüzden PyBullet senaryoları dikeyde daha zor.
- **Kamera bozulma modeli:** PyBullet'teki gerçekçi kamera modeli (100 ± 20 ms gecikme, bulanıklık, kazanç, gürültü)
  Gazebo'da yok. Gazebo kamerası ideal, gecikmesi de PyBullet'tekinden çok daha kısa: ~15–50 ms (§3a).
- **Örnek sayısı:** 30 senaryo PyBullet'teki 100 senaryodan az. Güven aralıkları geniş.

## 3. Bulunan sim-to-sim farkları
| # | Fark | Nasıl görüldü | Ne yapıldı |
|---|---|---|---|
| 1 | **Kontrolcü arayüzü:** güdümün 0.15 m'lik "havuç" hedefi, PX4'ün konum kazancıyla (`MPC_XY_P` ≈ 0.95 1/s) yatay hızı ~0.14 m/s'ye sınırlıyor. PyBullet'teki Crazyflie kontrolcüsü aynı hedefe çok daha sert tepki veriyordu | E: ileri besleme yokken dron 0.2 m/s'lik platformun 95 cm gerisinde kaldı | `TrajectorySetpoint.velocity` = IMM'in platform hızı tahmini (hız ileri beslemesi). Güdüm ve RL değişmedi |
| 2 | **Terminal hedef ofseti (`contact_offset` = 5 cm) = başarı eşiği (5 cm)** | E ve F: klasik yapı pad'in 5–9 cm üstünde asılı kalıyor. Son santimi RL indiriyor | Değiştirilmedi; PyBullet karşılaştırması bozulmasın diye. Klasik satırın düşüklüğünün ana sebebi bu |
| 3 | **Kamera dronun kendi gövdesini görüyor:** 120° FOV'da x500'ün bacakları ve kolları kadrajda. Pad görüntünün o tarafına düşünce etiket kapanıyor | F: 8 PAD_YOK. Sayaçlar kare geldiğini ama etiket bulunamadığını gösterdi; PNG'lerde bacak etiketin üstünde | Gövde görseli kameraya görünmez yapıldı (`visibility_flags` / `visibility_mask`). RL %60 → %73 |
| 4 | **Güneş gölgesi:** pervane ve bacak gölgesi etiketin üstüne düşüyordu | F: ilk teşhis buydu; gölgeyi kapatmak tek başına yetmedi, asıl sebep #3'tü | `cast_shadows=false` (PyBullet'e daha yakın) |
| 5 | **Dron ölçeği:** x500 (~2 kg), Crazyflie'dan (27 g) çok daha yavaş tepki veriyor | Klasik yapının 0.1–0.2 m/s'de bile zorlanması bununla tutarlı | Ayrıca ölçülmedi |

### 3a. Ölçülen kamera gecikmesi (Adım G1)
**Yöntem:** Görüntünün Gazebo zaman damgası, aynı saatle damgalanan dron odometrisiyle (`/gz/drone_odom`, 30 Hz)
karşılaştırıldı. Ölçüm 1 senaryoda (seed 104) iki uçuşla yapıldı: 1600 kare ulaştı, 270 kare IMM'e girdi.
Kod: `px4_bridge/landing_node.py` (`GECIKME` satırları); veri: `reports/faz8_f/g1_gecikme/`.

| Ölçüm | Medyan | p95 | Anlamı |
|---|---|---|---|
| `varis` (kare düğüme ulaştığında) | −12 ms | 4 ms | Kare, aynı anın odometrisinden **önce** geliyor |
| `kullanim` (kare IMM'e girdiğinde) | 16 ms | 32 ms | Ölçülen alt sınır |
| `isleme` (etiket + PnP) | 1.2 ms | 2.6 ms | Duvar saatiyle |

**Okuma:**
- Değerler 4 ms'nin katı; bu, Gazebo'nun adım süresi.
- "Şu an" bilgisi 30 Hz'lik odometriden geliyor, o yüzden kendisi 0–33 ms eski. Negatif `varis` değerleri bundan.
- Bu yüzden gerçek gecikme ölçülenden **0–33 ms fazla**:
  - IMM'in gördüğü toplam gecikme **~15–50 ms** (tahmini medyan ~30 ms).
  - PyBullet modelinin 100 ± 20 ms'sinin yaklaşık **2–6'da biri**.
- Gazebo, politikanın eğitimde gördüğünden **daha taze** ölçüm veriyor. Bu yüzden gecikme, Gazebo'daki kayıpların
  sebebi olamaz.
- **Ters yönde bir uyarı:** Gerçek bir donanımda gecikme (USB kamera, görüntü işleme, iletişim) Gazebo'dakinden
  büyük olabilir. Gazebo sonucu bu açıdan iyimser.

**PX4 saatiyle karşılaştırma kullanılamadı:** `vehicle_odometry.timestamp`, XRCE-DDS zaman eşitlemesi yüzünden
ROS'un sistem saatine (Unix zamanı) çevrilmiş geliyor; Gazebo'nun simülasyon saati değil.

**Not (#3):** Gerçek bir dronda da gövde kameranın görüş alanına girebilir. Bu bir tasarım sorunudur: kamera
yerleşimi ya da FOV seçimiyle çözülür. PyBullet'teki kamera gövdeyi hiç görmediği için bu risk orada ortaya çıkmadı.

## 4. Altyapıda öğrenilenler (WSL2 + PX4 + Gazebo)
| Sorun | Belirti | Çözüm |
|---|---|---|
| Fast DDS UDP keşfi WSL'in mirrored ağında çalışmıyor | ROS düğümleri birbirini görmüyor | `FASTDDS_BUILTIN_TRANSPORTS=SHM` (`~/.bashrc`) |
| Gazebo `GstCameraSystem` bellek sızıntısı (~20 MB/s) | WSL birkaç dakikada kilitleniyor | Dünya dosyasında eklenti listesi açıkça verildi, GstCamera hariç tutuldu |
| **WSL sistem saati ~30 s'de bir 2.48 s geri atılıyor** | Düğüm döngüsü 2.5 s donuyor, offboard kaybı ve failsafe | ROS zamanlayıcısı `STEADY_TIME` saatine bağlandı |
| PX4 `SYS_AUTOSTART` değişince parametreler sıfırlanıyor | Arm reddi, batarya failsafe'i | `NAV_DLL_ACT=0`, `SIM_BAT_MIN_PCT=100`, tek airframe (4001) |
| `pxh>` kabuğu toplu koşuda çıktıyı boğuyor | — | `px4 -d` (daemon) |
| BASLANGIC'te "kare numarası çift mi" kontrolü, kameranın 15 Hz'i ile döngünün 30 Hz'i kilitlenince ölçümlerin çoğunu atlıyordu | Pilotta PAD_YOK | "Yeni kare mi" kontrolü |
| **Ctrl+Z ile askıda kalan düğüm Fast DDS SHM kilidini tutuyor** | Sonraki bütün düğümlerde `open_and_lock_file failed`, 60 uçuşta 7 zaman aşımı | Süreci öldür; koşuları Ctrl+C ile kes |
| Seyrek: düğüm PX4'ten hiç veri alamıyor | 134 uçuşta 2 ZAMAN_ASIMI | Çözülmedi; tabloda başarısız sayıldı |

## 5. Bu fazın değerlendirmesi
- **Soru 1 (ne kadar çalışıyor?):** RL'li sistem, yeniden eğitim olmadan gerçek bir otopilot yığınında (PX4
  konum kontrolcüsü, asenkron ROS 2 mesajları, NED eksenleri, 2 kg dron) çalıştı. Başarı PyBullet'tekine yakın:
  %73'e karşı %81. Gazebo senaryolarında platform salınımı yok; bu yüzden bu yakınlık "kolay senaryoda yakın"
  diye okunmalı.
- **Soru 2 (fark nereden?):** Ölçülen kayıpların çoğu "arayüz" farklarından geliyor:
  - kontrolcünün hedefe tepkisi,
  - terminal ofset ile eşiğin çakışması,
  - kameranın gövdeyi görmesi.

  Politikanın kendisi hiçbir eşli senaryoda klasik yapıdan kötü olmadı.
- **RL'in rolü:** PyBullet'te RL'in katkısı +29 puandı (52 → 81). Gazebo'da +53 puan (20 → 73). Bu artışın büyük
  kısmı #2'den geliyor: RL, klasik yapının asılı kaldığı son santimleri indiriyor.

### 5a. Video (Adım G2, 2026-12-03)
Kayıt Gazebo penceresinden yapıldı (RTF ≈ 0.97–1.0). Klasör: `reports/faz8_g/`.

| Klip | Senaryo | Sonuç (düğüm kaydı) |
|---|---|---|
| `g2_v1.mp4` (21 s) | Statik platform, RL açık | ✔ 5.7 s; pad'e göre 4.8 cm, yatay 10 cm |
| `g2_v2.mp4` (33 s) | 0.2 m/s platform (seed 120), RL açık | ✔ 10.5 s; 4.9 cm, yatay 8.5 cm |
| `g2_v3.mp4` (29 s) | Aynı senaryo, RL kapalı | ✘ 12 s doldu; dron pad'in 28 cm üstünde, YAKLASMA fazında |

V2 ile V3 yan yana izlendiğinde ana bulgu görülüyor: aynı başlangıç ve aynı platform hareketiyle RL'li sistem iniyor,
RL'siz yapı inemiyor. V3, `f_ana2`'deki sonucu (29 cm) tekrarladı.

**İzlerken dikkat edilecekler:**
- **V3'ün sonunda dron platforma iniyor, ama bu inişi bizim sistemimiz yapmıyor.**
  - 12 s dolunca bölüm başarısız olarak bitiyor.
  - Düğüm PX4'e `NAV_LAND` komutu gönderiyor.
  - Platform da durduğu için PX4 kendi otomatik iniş moduyla duran platforma iniyor.
  - Başarı ölçütü, 12. saniyedeki durumdur.
- **V2'de platform gerçekten hareket ediyor:** 10.5 s'de (1.5, 0) noktasından (−0.31, −0.96) noktasına, yaklaşık 2 m.
  Görüntü dronu takip ettiği (Follow) için platform ekranda yerinde duruyor gibi görünüyor. Zemin dokusuz olduğundan
  hareket fark edilmiyor.
  - Gazebo'daki platform yalnız sabit hızla gidiyor; PyBullet'teki salınım ve heave burada yok (§2).
- Platform yalnız iniş sırasında (INIS) hareket ediyor. Bölüm bitince duruyor.

## 6. Açık kalanlar ve gelecek iş
- [x] **Video** (bitiş kriteri 1): `reports/faz8_g/` (§5a).
- [x] **Kamera gecikmesi ölçümü** (plan G maddesi): ~15–50 ms; PyBullet modeli 100 ± 20 ms (§3a).
- [ ] (İsteğe bağlı) Gecikmeyi kesinleştirmek için Gazebo odometrisini 250 Hz yayınlamak ya da gecikmeyi PyBullet'teki
  gibi yapay olarak 100 ms'ye çıkarıp F'yi tekrarlamak.
- [ ] PyBullet'teki gibi platform salınımı ve heave (Gazebo'da hız komutu betiği). Daha adil bir karşılaştırma için.
  IMM'e dalga frekansı kestirimi gerekir: PyBullet'te IMM'e platformun gerçek dalga frekansı veriliyordu.
- [ ] `contact_offset` / eşik çakışması: klasik yapıyı adil ölçmek için terminal hedefi pad yüzeyine indirmek
  (ayrı bir deney; PyBullet tarafında da tekrar).
- [ ] (Opsiyonel) PX4'ün yerleşik precland'i ile karşılaştırma (`LANDING_TARGET`).
- [ ] WSL saat kaynağının kök çözümü (`hyperv_clocksource_tsc_page`); şu an düğüm tarafında aşılıyor.
- Bilinen kısıtlar (PyBullet tarafı):
  - gym-pybullet-drones'un aksiyon tamponu (gözlemin son 15 aksiyonu) `reset()`'te sıfırlanmıyor. Her bölümün ilk ~0.5 s'sinde politika önceki bölümün aksiyonlarını görüyor; eğitim ve değerlendirmeler bu davranışla yapıldı. ROS 2 düğümü tamponu sıfırla başlatıyor.
  - Faz 7'de düzeltilen PID durum taşıma hatası, Faz 3–6 sayılarını etkilemiş olabilir.
  - Sensör füzyonu (IMU/GPS + kamera) kapsam dışı bırakıldı.

## 7. Dosyalar
| Ne | Nerede |
|---|---|
| Kurulum, çalıştırma, sorun giderme | `docs/PX4_GAZEBO.md` |
| Düğüm, köprü, betik | `px4_bridge/landing_node.py`, `obs_builder.py`, `frames.py`, `policy_np.py`, `run_batch.py` |
| Gazebo modelleri ve dünyalar | `px4_bridge/models/{x500_inis,inis_platform}`, `px4_bridge/worlds/inis_moving.sdf` |
| Ölçüm verisi | `reports/faz8_f/f_ana2/episodes_birlesik.csv` (nihai), `faz8_f/f_ana` (kamera gövdeyi görürken) |
| Teşhis kareleri | `reports/faz8_f/f_teshis/ucuslar/*.padyok.png` |
| Videolar + uçuş kayıtları | `reports/faz8_g/` (`g2_v1–v3.mp4`, `g2_v1–v3.csv`) |
