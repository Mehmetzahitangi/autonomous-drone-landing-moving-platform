# PX4 SITL + Gazebo ile çalıştırma (Faz 8)

PyBullet'te eğitilen iniş sistemini PX4 otopilotu ve Gazebo simülatöründe koşturmak için kurulum, günlük kullanım ve
bilinen sorunlar. Sonuçlar: [`reports/FAZ8_SONUC.md`](../reports/FAZ8_SONUC.md).

```
 PX4 SITL (otopilot) ⇄ Gazebo Harmonic (fizik + kamera)
      │ uXRCE-DDS (UDP 8888)                │ ros_gz_bridge
      ▼                                     ▼
 MicroXRCEAgent ──── ROS 2 Jazzy ──── px4_bridge/landing_node.py
                                     kamera → AprilTag → IMM-EKF → kapı → ZEM/ZEV güdüm → RL residual
                                     → TrajectorySetpoint (konum + hız ileri beslemesi) → PX4 offboard
```

## 1. Kurulum (Windows 11 + WSL2)

Doğrulanmış sürümler:

| Bileşen | Sürüm |
|---|---|
| Ubuntu (WSL2) | 24.04 |
| PX4 | v1.17.0 |
| Gazebo | Harmonic (gz-sim 8.15) |
| ROS 2 | Jazzy |
| Micro XRCE-DDS Agent | v2.4.3 |
| `px4_msgs` | `release/1.17` |

1. **PX4 + Gazebo:**
   ```bash
   git clone --recursive -b v1.17.0 https://github.com/PX4/PX4-Autopilot.git ~/PX4-Autopilot
   sudo bash ~/PX4-Autopilot/Tools/setup/ubuntu.sh --no-nuttx
   cd ~/PX4-Autopilot && make px4_sitl
   ```
2. **ROS 2 Jazzy:**
   - `ros-jazzy-desktop`, `ros-dev-tools` ve `ros-jazzy-ros-gz` paketlerini kur. Resmi `ros2-apt-source` yöntemini kullan.
   - ROS ortamını `.bashrc`'de otomatik yükleme; ayrıntısı §2'de.
3. **XRCE ajanı:**
   ```bash
   git clone -b v2.4.3 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git
   cd Micro-XRCE-DDS-Agent && mkdir build && cd build && cmake .. && make -j$(nproc)
   sudo make install && sudo ldconfig /usr/local/lib/
   ```
4. **ROS 2 çalışma alanı:**
   ```bash
   mkdir -p ~/ws/src && cd ~/ws/src
   git clone -b release/1.17 https://github.com/PX4/px4_msgs.git
   cd ~/ws && colcon build --symlink-install
   ```
5. **Python paketleri (WSL):** `numpy`, `scipy`, `filterpy`, `opencv-contrib-python` (en az 4.7).
   - ROS'un bağlı olduğu numpy 1.26'yı yükseltme. Bunun için `--no-deps` kullan:
     ```bash
     pip3 install --user --break-system-packages --no-deps opencv-contrib-python filterpy
     ```
6. **Bu projenin Gazebo modellerini PX4'e tanıt** (sembolik bağlantı; `<PROJE>` = bu reponun WSL'deki yolu):
   ```bash
   G=~/PX4-Autopilot/Tools/simulation/gz
   for m in x500_inis inis_platform inis_pad; do ln -s <PROJE>/px4_bridge/models/$m $G/models/$m; done
   for w in inis_moving inis_pad; do ln -s <PROJE>/px4_bridge/worlds/$w.sdf $G/worlds/$w.sdf; done
   ```
7. **Politika:** Düğüm `reports/faz7_res/policy_np.npz` dosyasını okur. Dosya repoda var.
   Yeniden üretmek için Windows'ta (SB3 ortamında):
   ```bash
   python tools/export_policy.py reports/faz7_res
   ```
8. **PX4 parametreleri** (bir kez, `pxh>` isteminde; kalıcı kaydedilir):
   ```
   param set NAV_DLL_ACT 0
   param set SIM_BAT_MIN_PCT 100
   ```
   - `NAV_DLL_ACT 0`: yer istasyonu (QGC) bağlı değilken de kalkışa izin verir.
   - `SIM_BAT_MIN_PCT 100`: simüle batarya boşalınca eve dönüşü (RTL) engeller.

### WSL'e özgü ayarlar (`~/.bashrc`)
```bash
export GALLIUM_DRIVER=d3d12                     # Gazebo GPU ile çizsin (yoksa yazılım çizici, pencere donar)
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA   # birden çok GPU varsa
export FASTDDS_BUILTIN_TRANSPORTS=SHM           # mirrored ağ modunda Fast DDS UDP keşfi çalışmıyor
ros() { source /opt/ros/jazzy/setup.bash && source ~/ws/install/setup.bash; }
```

## 2. Tek uçuş (4 terminal)

**Kural:** PX4'ü `ros` yazılmamış bir terminalde başlat. `ros-jazzy-ros-gz` kendi Gazebo kopyasını getiriyor; ROS ortamı
açık olunca iki Gazebo kopyası karışabilir.

| Terminal | Komut |
|---|---|
| 1 — PX4 + Gazebo (ROS'suz) | `cd ~/PX4-Autopilot/build/px4_sitl_default/rootfs && PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500_inis PX4_GZ_WORLD=inis_moving ../bin/px4` |
| 2 — XRCE ajanı | `MicroXRCEAgent udp4 -p 8888` (`session established` görülmeli) |
| 3 — Gazebo ↔ ROS 2 köprüsü | `ros && cd <PROJE>/px4_bridge && ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:=config/bridge_moving.yaml` |
| 4 — İniş düğümü | `ros && cd <PROJE>/px4_bridge && python3 landing_node.py --vx 0.2 --tag deneme` |

`landing_node.py` argümanları:

| Argüman | Anlamı |
|---|---|
| `--no-rl` | RL residual kapalı; yalnız klasik yapı uçar |
| `--vx --vy` | Platform hızı (m/s, Gazebo dünya ekseni). Platform yalnız iniş sırasında hareket eder |
| `--dx --dy --h` | Başlangıç noktası, pad'e göre (m) |
| `--tag`, `--outdir` | Uçuş kaydının (CSV) adı ve klasörü |

Pencere istemezsen Terminal 1'deki komutun başına `HEADLESS=1` ekle.

**Kapatma:** Terminal 1'de `shutdown`, diğerlerinde Ctrl+C. Her şeyi kapatmak için:
```bash
pkill -f "[b]in/px4"; pkill -f "[g]z sim"
```
Bir koşuyu **Ctrl+Z ile durdurma**; askıda kalan süreç ROS iletişiminin paylaşımlı bellek kilidini tutar (§4).

## 3. Toplu ölçüm
Terminal 2 ve 3 açık, Terminal 1 **kapalı** olmalı. Betik her uçuşta PX4 ve Gazebo'yu penceresiz olarak sıfırdan başlatır:
```bash
python3 run_batch.py --name f_ana2 --n 30 --seed0 100
```
- Her senaryo (seed) önce RL kapalı, sonra RL açık olarak uçulur.
- Senaryo dağılımı:
  - başlangıç, pad'e göre ±0.5 m yatay ve 0.55–0.95 m yukarıda;
  - platform 0–0.3 m/s sabit hızla, rastgele yönde.
- Çıktılar `reports/faz8_f/<ad>/` klasörüne yazılır:
  - `episodes.csv`: her uçuşun sonucu;
  - `dugum_*.log`, `px4_*.log`: düğüm ve PX4 kayıtları;
  - `ucuslar/*.csv`: uçuş boyunca adım adım kayıt.
- Sonda Wilson %95 güven aralıklı bir özet basılır.

## 4. Bilinen sorunlar
| Belirti | Sebep | Çözüm |
|---|---|---|
| ROS düğümleri birbirini görmüyor | WSL mirrored ağında Fast DDS UDP keşfi çalışmıyor | `FASTDDS_BUILTIN_TRANSPORTS=SHM` |
| WSL birkaç dakikada kilitleniyor (kameralı dünya) | PX4'ün `GstCameraSystem` eklentisi kare biriktiriyor (~20 MB/s) | `inis_*.sdf` dünyaları eklenti listesini açıkça veriyor, GstCamera dahil değil |
| Düğüm döngüsü düzenli aralıkla ~2.5 s donuyor, offboard kaybı | WSL sistem saati ~30 s'de bir geri atılıyor | Düğümün zamanlayıcısı `ClockType.STEADY_TIME` kullanıyor |
| `Arming denied` | `NAV_DLL_ACT > 0`, QGC bağlı değil | §1 madde 8 |
| Uçuşta kendiliğinden eve dönüş (RTL) | Simüle batarya boşalıyor | `SIM_BAT_MIN_PCT 100` |
| Parametreler kayboldu | PX4, `SYS_AUTOSTART` değişince parametreleri sıfırlıyor | Hep 4001 (`x500_inis`) kullan, ayarları yeniden yap |
| Toplu koşuda PX4 kaydı `pxh>` satırlarıyla doluyor | Etkileşimli kabuk boş girdi okuyor | `../bin/px4 -d` (betik bunu kullanıyor) |
| Düğümlerde `RTPS_TRANSPORT_SHM ... open_and_lock_file failed`, uçuşlar zaman aşımına düşüyor | Ctrl+Z ile askıda kalan eski düğüm SHM kilidini tutuyor | `pgrep -fa "landing_node\|run_batch"` ile bul ve öldür |
| PAD_YOK: kare geliyor ama etiket bulunamıyor | 120° kamera dronun bacaklarını görüyor | `x500_inis/model.sdf`: gövde görseline `visibility_flags=2`, kameraya `visibility_mask=1` (yapıldı) |
| Gazebo penceresi boş ya da donuk | WSLg / yazılım çizici | `glxinfo -B` ile çizicinin `D3D12 (NVIDIA ...)` olduğunu doğrula; gerekirse `wsl --update` |
