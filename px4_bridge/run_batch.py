"""
px4_bridge/run_batch.py — Faz 8 Adım F: toplu iniş ölçümü (PX4 SITL + Gazebo).

Her deneme: PX4 + Gazebo'yu PENCERESİZ ve SIFIRDAN başlat (dron orijinde, platform başlangıç yerinde) ->
landing_node.py'yi bir senaryoyla çalıştır -> sonucu CSV'ye ekle -> PX4 + Gazebo'yu kapat.
Her senaryo İKİ kez koşulur: RL kapalı ve RL açık (aynı başlangıç, aynı platform hareketi = eşli karşılaştırma).

ÖNKOŞUL: Terminal 2'de XRCE ajanı ve Terminal 3'te köprü (bridge_moving.yaml) AÇIK; Terminal 1 KAPALI
(bu betik PX4'ü kendisi başlatıp kapatıyor).
Kullanım (🐧, `ros` sonrası, px4_bridge/ içinden):  python3 run_batch.py --name f_pilot --n 2 --seed0 0
"""
import argparse, csv, json, math, os, pathlib, subprocess, time
import numpy as np

PROJ   = pathlib.Path(__file__).resolve().parent.parent
ROOTFS = pathlib.Path.home() / "PX4-Autopilot/build/px4_sitl_default/rootfs"
NODE   = pathlib.Path(__file__).resolve().parent / "landing_node.py"

# Senaryo dağılımı (PyBullet env'e yakın): başlangıç pad'e göre ±0.5 m yatay, pad'den 0.55–0.95 m yukarıda
# (env: z0 0.6–1.0, pad yüzeyi 0.07); platform sabit hız, rastgele yön.
XY_MAX, H_LO, H_HI = 0.5, 0.55, 0.95


def senaryo(seed, v_max):
    r = np.random.default_rng(seed)
    dx, dy = r.uniform(-XY_MAX, XY_MAX, 2)
    h = r.uniform(H_LO, H_HI)
    v = r.uniform(0.0, v_max)
    yon = r.uniform(0.0, 2 * math.pi)
    return dict(seed=seed, dx=dx, dy=dy, h=h, v=v, yon_deg=math.degrees(yon),
                vx=v * math.cos(yon), vy=v * math.sin(yon))


def sim_kapat():
    """PX4 ve Gazebo'yu (sunucu + varsa pencere) kapat. Köprü ve ajan açık kalır."""
    subprocess.run(["pkill", "-f", "[b]in/px4"], check=False)
    subprocess.run(["pkill", "-f", "[g]z sim"], check=False)
    time.sleep(3)


def sim_baslat(log_path):
    """PX4 + Gazebo'yu penceresiz başlat. ROS ortamı OLMADAN (ROS'un Gazebo kopyası PX4 eklentileriyle karışmasın)."""
    env = {"HOME": str(pathlib.Path.home()),
           "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
           "HEADLESS": "1", "PX4_SYS_AUTOSTART": "4001", "PX4_SIM_MODEL": "gz_x500_inis",
           "PX4_GZ_WORLD": "inis_moving",
           "GALLIUM_DRIVER": "d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA"}
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "PULSE_SERVER"):   # WSLg çizim için
        if k in os.environ:
            env[k] = os.environ[k]
    return subprocess.Popen(["../bin/px4", "-d"], cwd=ROOTFS, env=env, stdin=subprocess.DEVNULL,
                            stdout=open(log_path, "w"), stderr=subprocess.STDOUT, start_new_session=True)

def dugum_kos(sc, rl, tag, outdir, timeout_s, log_path):
    """landing_node.py'yi çalıştır, çıktısını log_path'e kaydet, SONUC_JSON satırını oku. Zaman aşımında None."""
    cmd = ["python3", str(NODE), "--tag", tag, "--outdir", outdir,
           "--vx", f"{sc['vx']:.4f}", "--vy", f"{sc['vy']:.4f}",
           "--dx", f"{sc['dx']:.4f}", "--dy", f"{sc['dy']:.4f}", "--h", f"{sc['h']:.4f}"]
    if not rl:
        cmd.append("--no-rl")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        out = (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        parca = [x.decode(errors="replace") if isinstance(x, bytes) else (x or "") for x in (e.stdout, e.stderr)]
        log_path.write_text("".join(parca) + "\n[ZAMAN ASIMI]\n")
        return None
    log_path.write_text(out)
    for line in out.splitlines():
        if line.startswith("SONUC_JSON "):
            return json.loads(line[len("SONUC_JSON "):])
    return None

def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - w, c + w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="koşu adı -> reports/faz8_f/<name>/")
    ap.add_argument("--n", type=int, default=30, help="senaryo sayısı (her biri RL kapalı + açık)")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--v-max", type=float, default=0.3, help="platform hızı üst sınırı (m/s)")
    ap.add_argument("--timeout", type=float, default=150.0, help="deneme başına süre sınırı (s)")
    a = ap.parse_args()

    out = PROJ / "reports/faz8_f" / a.name; out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "episodes.csv"
    alanlar = ["seed", "rl", "v", "yon_deg", "vx", "vy", "dx", "dy", "h", "ok", "why", "t", "h_end", "horiz",
               "vrel", "max_gap", "sure_s"]
    yeni = not csv_path.exists()
    fh = open(csv_path, "a", newline=""); w = csv.DictWriter(fh, fieldnames=alanlar)
    if yeni:
        w.writeheader()

    for i in range(a.n):
        sc = senaryo(a.seed0 + i, a.v_max)
        for rl in (False, True):
            tag = f"{a.name}_s{sc['seed']:03d}_{'rl' if rl else 'norl'}"
            t0 = time.time()
            sim_kapat()
            sim_baslat(out / f"px4_{tag}.log")
            res = dugum_kos(sc, rl, tag, f"reports/faz8_f/{a.name}/ucuslar", a.timeout, out / f"dugum_{tag}.log")
            sim_kapat()
            row = dict(seed=sc["seed"], rl=int(rl), v=round(sc["v"], 3), yon_deg=round(sc["yon_deg"], 1),
                       vx=round(sc["vx"], 3), vy=round(sc["vy"], 3), dx=round(sc["dx"], 3),
                       dy=round(sc["dy"], 3), h=round(sc["h"], 3), sure_s=round(time.time() - t0, 1))
            if res is None:
                row.update(ok=0, why="ZAMAN_ASIMI")
            else:
                r = res.get("result") or {}
                row.update(ok=int(bool(r.get("ok", False))), why=r.get("why", "OK" if r.get("ok") else "FAIL"),
                           t=r.get("t"), h_end=r.get("h"), horiz=r.get("horiz"), vrel=r.get("vrel"),
                           max_gap=res.get("max_gap"))
            w.writerow(row); fh.flush()
            print(f"[{i + 1}/{a.n}] seed={sc['seed']} {'RL ' if rl else 'KLS'} v={sc['v']:.2f} "
                  f"-> {'BASARILI' if row['ok'] else 'BASARISIZ'} ({row['why']}) {row['sure_s']} s", flush=True)
    fh.close()

    # özet (dosyadaki TÜM satırlar)
    rows = list(csv.DictReader(open(csv_path)))
    print("\n== OZET:", csv_path)
    for rl in ("0", "1"):
        s = [r for r in rows if r["rl"] == rl]; k = sum(int(r["ok"]) for r in s); lo, hi = wilson(k, len(s))
        print(f"{'RL acik ' if rl == '1' else 'Klasik  '}: {k}/{len(s)} = {100 * k / max(len(s), 1):.0f}% "
              f"(95% CI {100 * lo:.0f}-{100 * hi:.0f}%)")
    print("Basarisizlik turleri:", sorted({r['why'] for r in rows if r['ok'] == '0'}))


if __name__ == "__main__":
    main()