# Sürü İHA Formasyon Simülasyonu (ROS 2 Jazzy)

[![CI](https://github.com/UlasGokkaya/swarmsimulation/actions/workflows/ci.yml/badge.svg)](https://github.com/UlasGokkaya/swarmsimulation/actions/workflows/ci.yml)

1 lider ve N (varsayılan 4) takipçi İHA'dan oluşan, **V formasyonunda** uçan ve **Artificial Potential Fields (APF)** ile dinamik engellerden kaçan, çok düğümlü (multi-node) bir ROS 2 simülasyonu. Mesaj gecikmesi, formasyon hatası ve çarpışmasızlık `pytest` ve `launch_testing` ile otomatik doğrulanır.

> **Durum:** Tamamlandı — P0, P1 ve P2 dahil **15/15 issue** uygulandı ve Docker (`osrf/ros:jazzy-desktop`) içinde doğrulandı.

**Kapsadığı alanlar:** Güdüm ve İnsansız Sistemler · Algoritma Tasarımı · Yazılım Test Tasarımı

---

## Mimari

```mermaid
flowchart LR
    subgraph Görev
        L[leader_node<br/>waypoint rota + hız]
        O[obstacle_node<br/>hareketli engeller]
    end

    subgraph Sürü["Takipçiler (ns: /uav1 … /uavN)"]
        F1[follower_node uav1]
        F2[follower_node uav2]
        F3[follower_node uav3]
        F4[follower_node uav4]
    end

    S[sim_node<br/>kinematik entegratör 50 Hz]
    M[monitor_node<br/>metrikler + CSV]
    R[(RViz2)]

    L -- /leader/cmd_vel --> S
    S -- /leader/odom --> F1 & F2 & F3 & F4
    O -- /obstacles --> F1 & F2 & F3 & F4
    F1 & F2 & F3 & F4 -- /uavN/cmd_vel --> S
    S -- /uavN/odom --> F1 & F2 & F3 & F4
    S -- /uavN/odom, /leader/odom --> M
    O -- /obstacles --> M
    M -- /swarm/metrics --> R
    S -- TF + Marker --> R
    O -- MarkerArray --> R
```

Metin sürümü:

```
                /leader/odom (Odometry)             /obstacles (ObstacleArray)
 leader_node ─────────────┬────────────────┐        obstacle_node (hareketli engeller)
 (waypoint/rota, hız)     │                │               │
                          ▼                ▼               ▼
              follower_node ×N (ns: /uav1../uavN)  ← /uavN/odom (komşular, çarpışma önleme)
              - formasyon slotu: lider gövde çerçevesinde V ofseti
              - APF: çekici (slot) + itici (engeller + komşular)
              - hız/ivme sınırlama → /uavN/cmd_vel
                          │
                          ▼
              sim_node (kinematik entegratör, 50 Hz): cmd_vel → odom, TF yayınlar
                          │
              monitor_node: formasyon RMS hatası, min mesafe, gecikme → /swarm/metrics + CSV
              RViz2: TF, Marker (İHA'lar, engeller, slotlar, potansiyel vektörleri)
```

### Düğümler

| Düğüm | Görev | Yayınlar | Abone olur |
|---|---|---|---|
| `leader_node` | YAML'daki waypoint listesini sabit hız ve yumuşak yaw dönüşüyle izler | `/leader/cmd_vel` | `/leader/odom` |
| `follower_node` ×N | Formasyon slotunu hesaplar, APF ile engel/komşu kaçınma, hız/ivme saturasyonu | `/uavN/cmd_vel` | `/leader/odom`, `/uavN/odom`, komşu `/uavK/odom`, `/obstacles` |
| `sim_node` | Tüm araçlar için kinematik model (2.5D noktasal kütle + yaw), birinci dereceden hız takibi | `/leader/odom`, `/uavN/odom`, `/tf`, `Marker` | `/leader/cmd_vel`, `/uavN/cmd_vel` |
| `obstacle_node` | 2–3 dinamik engeli doğrusal/dairesel yörüngede, lider rotasını kesecek şekilde hareket ettirir | `/obstacles`, `MarkerArray` | — |
| `monitor_node` | Formasyon RMS hatası, min İHA–İHA / İHA–engel mesafesi, uçtan uca gecikme; CSV kaydı | `/swarm/metrics` | tüm `odom`'lar, `/obstacles` |

### Mesaj tipleri

| Topic | Tip |
|---|---|
| `*/cmd_vel` | `geometry_msgs/TwistStamped` |
| `*/odom` | `nav_msgs/Odometry` |
| `/obstacles` | `swarm_interfaces/ObstacleArray` (konum, hız, yarıçap) |
| `/swarm/metrics` | `swarm_interfaces/FormationMetrics` |

**Gecikme ölçümü:** Her mesajın `header.stamp` alanı yayınlanırken atanır; alıcı `now() − stamp` farkını hesaplar ve `monitor_node`'a raporlar.

### Tasarım ilkesi: ROS'tan bağımsız çekirdek

Algoritmalar (`swarm_formation/core/`) saf Python + NumPy'dır ve ROS'a bağımlı değildir. Düğümler bu çekirdeğin ince sarmalayıcılarıdır. Böylece:

- algoritmalar ROS ayağa kaldırılmadan, hızlı ve deterministik birim testleriyle doğrulanır,
- entegrasyon davranışı ayrıca `launch_testing` ile gerçek düğümler üzerinde test edilir.

---

## Algoritmalar

### Formasyon

Takipçi *i* için hedef slot, liderin gövde çerçevesinde tanımlı ofsetin dünya çerçevesine dönüştürülmesiyle bulunur:

$$
\mathbf{s}_i = \mathbf{p}_L + R(\psi_L)\,\mathbf{o}_i
$$

V formasyonu için, *k* kanattaki sıra, *d* aralık, *θ* V açısı olmak üzere:

$$
\mathbf{o}_i = \left(-k\,d,\; \pm k\,d\,\tan\tfrac{\theta}{2}\right)
$$

Takipçiler sırayla sağ/sol kanada atanır. Çizgi ve elmas formasyonları da aynı arayüzle tanımlanır.

### Artificial Potential Fields

$$
\mathbf{F} = k_{att}(\mathbf{s}_i - \mathbf{p}_i) + k_{ff}\,\mathbf{v}_L + \sum_{j \in \text{engel} \cup \text{komşu}} \mathbf{F}_{rep,j}
$$

$$
\mathbf{F}_{rep,j} =
\begin{cases}
k_{rep}\left(\dfrac{1}{\rho_j} - \dfrac{1}{\rho_0}\right)\dfrac{1}{\rho_j^2}\,\nabla\rho_j & \rho_j < \rho_0 \\
0 & \rho_j \ge \rho_0
\end{cases}
$$

- **İleri besleme** (`k_ff · v_L`): takipçinin lideri gecikmesiz izlemesini sağlar.
- **Yerel minimum kaçışı:** itici kuvvete 90° döndürülmüş teğetsel bir bileşen eklenir; araç engelin etrafından dolaşır.
- Çıkış komutu `v_max` ve `a_max` ile saturasyona uğratılır.

---

## Test stratejisi

| Test | Tür | Kabul kriteri (başlangıç, ayarlanabilir) |
|---|---|---|
| Formasyon slot geometrisi, çerçeve dönüşümü | pytest birim | analitik değerle tolerans 1e-9 |
| APF: engelsizken kuvvet yalnızca çekici; ρ ≥ ρ0 iken itici yok; simetri | pytest birim | özellik testleri |
| Saturasyon, metrik hesapları | pytest birim | sınır değerleri |
| **Mesaj gecikmesi** lider → takipçi | launch_testing | ortalama < 5 ms, p99 < 20 ms (yerel DDS) |
| **Formasyon hatası** (engelsiz, düz rota) | launch_testing | 10 s içinde yakınsama, sonrasında RMS < 0.3 m |
| **Çarpışmasızlık** (dinamik engelli senaryo) | launch_testing | min İHA–engel > güvenlik yarıçapı, min İHA–İHA > 1 m |
| Temiz kapanış | launch_testing post-shutdown | tüm süreçler exit code 0 |

`core/` için `pytest-cov` ile kapsam hedefi > %90; tümü GitHub Actions'ta çalışır.

---

## Demo ve Görseller

![Sürü Formasyon Demosu](docs/assets/swarm_demo.gif)

![Formasyon Hatası](docs/assets/formation_error.png)

![Yörüngeler](docs/assets/trajectories.png)

![Minimum Mesafeler](docs/assets/min_distances.png)

---

## Ölçülen Sonuçlar

| Ölçüm | Sonuç | Kriter |
|---|---|---|
| `core/` birim testleri (pytest-cov) | 286 passed, toplam kapsam **%96.95** (`formation.py` %100, `apf.py` %97, `kinematics.py` %97, `metrics.py` %92) | kapsam > %90 |
| Python ↔ C++ parity (`test_parity` GoogleTest) | **22/22 passed** (`1e-9` tolerans) | `1e-9` |
| Mesaj gecikmesi (`test_latency.launch.py`, `n=1000`) | Python ort. `3.785 ms` / p99 `6.164 ms`; C++ ort. `1.218 ms` / p99 `3.079 ms` | `< 5 ms` / `< 20 ms` |
| Formasyon hatası (`test_formation_error.launch.py`, engelsiz) | Python ort. RMS `0.0147 m` (maks. `0.0945 m`); C++ ort. RMS `0.0166 m` (maks. `0.1635 m`) | `< 0.30 m` |
| Çarpışmasızlık (`test_collision_free.launch.py`, dinamik engeller) | Python min İHA–İHA `1.313 m`, min İHA–engel `0.699 m`, final RMS `0.0143 m`; C++ min İHA–İHA `1.364 m`, min İHA–engel `0.821 m`, final RMS `0.0000 m` | `> 1.0 m` / `> 0.5 m` |
| Formasyon değişimi ve lider failover (`test_formation_switch_failover.launch.py`, `v → line → diamond` + `SIGINT`) | Python failover `0.80 s`, min İHA–İHA `1.558 m`, en iyi RMS `0.0094 m`; C++ failover `0.84 s`, min İHA–İHA `1.555 m`, en iyi RMS `0.0179 m` | — |
| Temiz kapanış (`post_shutdown_test`) | Python & C++ tüm düğümler **exit code 0** | exit code 0 |

---

## Python (`rclpy`) vs C++ (`rclcpp`, `-O3`) Performans Karşılaştırması

`n=5000`, 25 s, 4 takipçi + dinamik engeller, kaynak: `metrics/benchmark_results.json`.

| Metrik | Python (`rclpy`) | C++ (`rclcpp`, `-O3`) | Fark |
|---|---|---|---|
| Mean latency | `4.704 ms` | **`1.438 ms`** | **3.27× hızlı** |
| Median latency | `4.535 ms` | **`1.333 ms`** | **3.40× hızlı** |
| p95 latency | `7.195 ms` | **`2.524 ms`** | **2.85× düşük** |
| p99 latency | `8.746 ms` | **`3.346 ms`** | **2.61× düşük** |
| Max latency | `14.047 ms` | **`5.611 ms`** | **2.50× düşük** |
| Toplam CPU (4 takipçi) | `171.40%` | **`26.52%`** | **6.46× düşük CPU** |
| Takipçi başına CPU | `42.85%` | **`6.63%`** | — |

---

## Repo yapısı

```
swarmsimulation/
├── docker/Dockerfile, docker-compose.yml      # osrf/ros:jazzy-desktop tabanlı geliştirme ortamı
├── src/
│   ├── swarm_interfaces/   (ament_cmake)      # FormationMetrics.msg, Obstacle.msg, ObstacleArray.msg
│   └── swarm_formation/    (ament_python)
│       ├── swarm_formation/
│       │   ├── core/                          # ROS'tan bağımsız algoritmalar
│       │   │   ├── formation.py   # V / çizgi / elmas slot üreteci
│       │   │   ├── apf.py         # çekici + itici + teğetsel kuvvet
│       │   │   ├── kinematics.py  # saturasyon, entegrasyon
│       │   │   └── metrics.py     # RMS hata, min ayrım mesafesi
│       │   ├── leader_node.py, follower_node.py, sim_node.py
│       │   ├── formation_manager_node.py
│       │   ├── obstacle_node.py, monitor_node.py
│       │   └── qos.py                         # paylaşılan QoS ve dönüşüm yardımcıları
│       ├── config/swarm_params.yaml
│       ├── launch/swarm.launch.py             # num_followers:=4, follower_impl:=python|cpp
│       ├── rviz/swarm.rviz
│       └── test/
│           ├── test_formation.py, test_apf.py, test_metrics.py, test_kinematics.py
│           ├── test_latency.launch.py
│           ├── test_formation_error.launch.py
│           ├── test_collision_free.launch.py
│           └── test_formation_switch_failover.launch.py
│   └── swarm_formation_cpp/ (ament_cmake)     # C++17 (rclcpp, -O3) takipçi portu
│       ├── include/swarm_formation_cpp/       # formation, apf, kinematics, qos
│       ├── src/follower_node.cpp
│       └── test/                              # golden_vectors.hpp + test_parity.cpp (GoogleTest)
├── scripts/
│   ├── plot_metrics.py
│   ├── generate_golden_vectors.py             # parity testleri için referans vektör üreteci
│   └── benchmark_py_vs_cpp.py                 # rclpy ↔ rclcpp performans karşılaştırması
├── docs/assets/                               # demo GIF ve metrik grafikleri
├── metrics/benchmark_results.json             # benchmark çıktısı
├── .github/workflows/ci.yml
└── README.md
```

---

## Çalıştırma

```bash
xhost +local:docker                       # RViz2 için X11 izni
docker compose -f docker/docker-compose.yml run --rm ros

# konteyner içinde
colcon build --symlink-install
source install/setup.bash

# simülasyonu başlat (follower_impl:=python veya cpp)
ros2 launch swarm_formation swarm.launch.py num_followers:=4 follower_impl:=python

# formasyon değiştirme servisi
ros2 service call /swarm/set_formation swarm_interfaces/srv/SetFormation "{formation_type: 'diamond', spacing: 2.0}"

# testler
colcon test --executor sequential --return-code-on-test-failure
colcon test-result --verbose
launch_test src/swarm_formation/test/test_latency.launch.py

# metrik grafikleri ve performans karşılaştırması
python3 scripts/plot_metrics.py metrics/demo_run.csv --out-dir docs/assets
python3 scripts/benchmark_py_vs_cpp.py --duration 25 --out metrics/benchmark_results.json
```

---

## Yol Haritası

Ayrıntılar ve kabul kriterleri GitHub Issues'ta.

**P0 — Çekirdek**
- [x] Docker/compose ortamı + colcon iskelet paketleri
- [x] `core/formation.py` V-formasyon slot üreteci + birim testleri
- [x] `core/apf.py` + `core/kinematics.py` + birim testleri
- [x] `sim_node` kinematik entegratör
- [x] `leader_node` waypoint rota
- [x] `follower_node` formasyon + APF

**P1 — Entegrasyon ve test**
- [x] `obstacle_node` + `swarm.launch.py` + RViz yapılandırması
- [x] `monitor_node` + `FormationMetrics.msg` + CSV kaydı
- [x] launch_testing: mesaj gecikmesi
- [x] launch_testing: formasyon hatası
- [x] launch_testing: çarpışmasızlık
- [x] GitHub Actions CI

**P2 — Sunum ve ekstralar**
- [x] Grafikler, GIF, sonuç tablosu
- [x] `follower_node` C++ (rclcpp) portu + performans karşılaştırması
- [x] Formasyon değiştirme servisi + lider failover
