# Hareketli Platforma Otonom İniş

Bir dronun hareket hâlindeki bir platforma (gemi güvertesi, araç, USV) **kamerayla otonom ve yumuşak inişi**.
Sistem PyBullet'te geliştirilip eğitildi. Ardından yeniden eğitilmeden **PX4 otopilotu + Gazebo + ROS 2** zincirinde
doğrulandı (sim-to-sim).

```
kamera (gövdeye sabit, 120°) → AprilTag (iç içe 36h11) → IMM-EKF (platform durumu)
   → "önce hizalan, sonra in" kapısı → ZEM/ZEV güdüm → + SAC residual (±5 cm) → alt kontrolcü (PID / PX4)
```

RL burada **güdüm katmanında küçük bir düzeltme** olarak çalışıyor. Alçak seviye kontrol PID'de (PyBullet) ya da PX4'te,
platform kestirimi IMM-EKF'te kalıyor (GNC katmanlaması).

## Sonuçlar

| Ortam | Klasik yapı (residual = 0) | Klasik + RL residual (`faz7_res`) | Deneme |
|---|---|---|---|
| PyBullet, gerçekçi kamera modeli | %52 | **%81** | 100 eşli senaryo |
| **PX4 SITL + Gazebo** | %20 | **%73** (GA %56–86) | 30 eşli senaryo |

**Gazebo'da eşli karşılaştırma:** RL 16 senaryoyu kurtardı, **hiçbirini bozmadı**.

Sim-to-sim sırasında bulunan farklar:
- **Hız ileri beslemesi:** PX4'ün konum kontrolcüsü güdümün kısa hedeflerine yumuşak tepki veriyor; hız ileri beslemesi
  eklenmeden dron 0.2 m/s'lik platformu yakalayamadı.
- **Kamera dronun kendi bacaklarını görüyordu:** gövde kameraya görünmez yapılınca RL'in başarısı %60'tan %73'e çıktı.
- **Kamera gecikmesi:** Gazebo'da ~15–50 ms. PyBullet modelinde 100 ms'ydi.

**Video:** [`reports/faz8_g/`](reports/faz8_g/)
- `g2_v1.mp4`: statik platform.
- `g2_v2.mp4`: 0.2 m/s platform, RL açık.
- `g2_v3.mp4`: aynı senaryo, RL kapalı.

## Gelişim (fazlar)
| Faz | Ne yapıldı | Sonuç | Rapor |
|---|---|---|---|
| 1–2 | Hareketli platform ortamı (gym-pybullet-drones) + IMM-EKF; ZEM/ZEV + PD klasik güdüm | Doğrulanmış klasik iniş | — |
| 3 | Düz SAC ile iniş | 10/10 | — |
| 4 | IMM-EKF kapalı çevrim (POMDP), residual RL, platform randomizasyonu + dikey heave | %90–100, konum RMSE 0.02–0.03 m | `reports/faz4*/SONUC.md` |
| 5 | Rüzgâr: domain randomization, RARL, CBF kalkanı | Rüzgâr kuvvetinin yanlış noktaya uygulandığı fizik hatası bulundu ve düzeltildi. Sonrasında klasik taban rüzgâra zaten dayanıklı çıktı; DR ve RARL onu geçemedi | [`FAZ5_SONUC.md`](reports/FAZ5_SONUC.md) |
| 6 | CBF güvenlik kalkanı + kalkanla eğitim | En kötü temas hızı 2.37 → 0.64 m/s | [`faz6_cbf/SONUC.md`](reports/faz6_cbf/SONUC.md) |
| 7 | Gerçek görsel algı: AprilTag, gecikme, bulanıklık, gürültü | Kamerayla %59 → kapıyla %78 → yeniden eğitimle **%81** | [`FAZ7_SONUC.md`](reports/FAZ7_SONUC.md) |
| 8 | PX4 SITL + Gazebo + ROS 2'ye taşıma | **%73** (PyBullet'te %81) | [`FAZ8_SONUC.md`](reports/FAZ8_SONUC.md) |

## Klasör yapısı
| Klasör | İçerik |
|---|---|
| `env/` | Hareketli platform ortamı (gym-pybullet-drones üstüne): platform hareketi, kamera ölçüm kuyruğu, alçalma kapısı |
| `estimation/` | IMM-EKF platform durum kestirimi |
| `guidance/` | ZEM/ZEV güdüm, "önce hizalan, sonra in" kapısı |
| `perception/` | AprilTag tespiti, pad poz çözümü, gerçekçi kamera modeli, marker üretici |
| `safety/` | CBF güvenlik kalkanı |
| `rl/` | SAC eğitim ve değerlendirme betikleri (`train_faz7.py`, `eval_faz7.py`, …) |
| `px4_bridge/` | ROS 2 iniş düğümü, NED↔ENU dönüşümleri, numpy politika, Gazebo modelleri/dünyaları, toplu ölçüm betiği |
| `tools/` | Politikayı numpy'a aktarma (`export_policy.py`) |
| `reports/` | Faz raporları, değerlendirme tabloları (CSV), videolar |
| `docs/` | PX4/Gazebo kurulum ve çalıştırma rehberi |

## Çalıştırma
**PyBullet (Windows ya da Linux, Python 3.12):**
```
conda create -n inis_drone python=3.12 && conda activate inis_drone
pip install -r requirements.txt
pip install git+https://github.com/utiasDSL/gym-pybullet-drones.git
python rl/eval_faz7.py --tag faz7_final --model faz7 --cam realistic --ep-len 12 --env "{\"align_cfg\": {}}"
```
Eğitilmiş model ağırlıkları (`*.zip`, `*.pkl`) boyut nedeniyle repoda değil; `rl/train_faz7.py` ile yeniden üretilebilir.
PX4 tarafının kullandığı numpy politikası (`reports/faz7_res/policy_np.npz`) repoda var.

**PX4 SITL + Gazebo (WSL2 / Ubuntu 24.04):** [`docs/PX4_GAZEBO.md`](docs/PX4_GAZEBO.md)

> Proje yolu yalnız ASCII karakter içermeli. PyBullet ve PX4 gibi araçlar Windows'ta Unicode karakterli yolları açamıyor.
