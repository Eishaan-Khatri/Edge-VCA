<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/YOLOv8-Nano-FF6F00?style=for-the-badge&logo=yolo&logoColor=white" alt="YOLOv8">
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/Inference-CPU_Only-10B981?style=for-the-badge" alt="CPU Only">
  <img src="https://img.shields.io/badge/Cloud-Not_Required-EF4444?style=for-the-badge" alt="No Cloud">
</p>

<h1 align="center">Edge AI — Video Content Analysis</h1>

<p align="center">
  <strong>Real-time, privacy-preserving video analytics running entirely on commodity CPU hardware.</strong><br>
  No GPU · No Cloud · No Dedicated AI Hardware
</p>

<p align="center">
  <a href="https://eishaan-khatri.github.io/Edge-VCA/">🌐 Live Project Page</a> &nbsp;·&nbsp;
  <a href="#-quick-start">🚀 Quick Start</a> &nbsp;·&nbsp;
  <a href="#-architecture">🏗️ Architecture</a> &nbsp;·&nbsp;
  <a href="#-benchmarks">📊 Benchmarks</a> &nbsp;·&nbsp;
  <a href="#-demo">🎬 Demo</a>
</p>

---

## 📖 Overview

This project implements a complete **Video Content Analysis (VCA)** pipeline for industrial surveillance that runs in real-time on standard laptop CPUs. It was developed as a **Bachelor's Thesis Project (BTP)** at Rajiv Gandhi Institute of Petroleum Technology (RGIPT), motivated by the study of Proscend Communications' commercial **VCA DLOT** (Deep Learning Object Tracking) system during an industrial internship.

The prototype **replicates** the core analytics of the proprietary DLOT system and **extends** it with two capabilities not publicly available in the commercial product:

| Capability | VCA DLOT | This Project |
|:--|:--:|:--:|
| Object Detection | Proprietary | ✅ YOLOv8-Nano (open) |
| Multi-Object Tracking | Closed-source | ✅ Custom IoU Tracker |
| Zone/Perimeter Alerts | ✅ | ✅ Interactive polygons |
| People Counting | ✅ | ✅ Entry/exit set logic |
| Dwell Time & Loitering | ✅ | ✅ Configurable thresholds |
| No Cloud Dependency | AI Bridge HW | ✅ Standard CPU |
| **Speed Estimation** | ❌ Not available | ✅ **Physics-based** |
| **Motion Heatmap** | ❌ Not present | ✅ **JET colourmap** |
| **Failure Mode Docs** | ❌ Undisclosed | ✅ **3-condition eval** |

---

## ✨ Features

### 🔍 YOLOv8-Nano Detection
3.2M parameter model performing single-pass inference at **40.8 ms** per frame. Filtered to `person` class with a 0.4 confidence threshold — zero false positives under normal office lighting.

### 🆔 Custom IoU Centroid Tracker
Built from scratch for full algorithmic transparency. Uses bounding-box Intersection-over-Union for frame-to-frame association rather than naive Euclidean distance — achieving **0% ID switches** under standard intersection conditions.

### ⚡ Physics-Based Speed Estimation
Converts pixel displacement into real-world velocity (m/s) using the detected bounding-box height as a dynamic calibration proxy for average human height (1.7 m). Classifies movement into three regimes:

| Speed Range | Classification | System Response |
|:--|:--|:--|
| < 0.5 m/s | Stationary | Label suppressed |
| 0.5 – 2.2 m/s | Normal Walking | Speed shown in label |
| > 2.2 m/s | Abnormal (Running) | 🔴 Red box + FAST alert |

### 📐 Interactive Zone Analytics
Draw polygonal surveillance zones directly on the live video feed. The system uses ray-casting (`cv2.pointPolygonTest`) to determine zone membership and tracks:
- **Entry/Exit counts** with running totals
- **Per-person dwell time** with configurable loitering alerts (default: 4s)
- **Crowd density** with configurable threshold alerts

### 🌡️ Motion Heatmap
A `float32` accumulator builds a movement density map over the session. Press **H** to toggle a JET colourmap overlay — useful for identifying bottleneck corridors, optimising patrol routes, and informing facility layout decisions.

### 📊 Live Dashboard
A 300px analytics panel composited in real-time displaying:
- FPS & inference latency
- Active tracking count
- Average & maximum speed
- Loitering count
- Entry/exit flow summary
- Zone status indicators
- Timestamped alert log

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- A webcam (or any `.mp4` video file)
- Any laptop with an i5/i7 CPU

### Installation

```bash
# Clone the repository
git clone https://github.com/Eishaan-Khatri/Edge-VCA.git
cd Edge-VCA

# Install dependencies
pip install ultralytics opencv-python numpy
```

### Run

```bash
# Live webcam inference
python demo2.py

# Pre-recorded video
python demo2.py path/to/video.mp4
```

The system launches in two phases:

1. **Zone Setup** — Draw surveillance zones on the live feed
2. **Tracking** — Real-time detection, tracking, and analytics

---

## 🎮 Controls

### Zone Setup Phase
| Key | Action |
|:--|:--|
| `Left Click` | Add polygon vertex |
| `Right Click` | Undo last vertex |
| `Enter` / `Space` | Save current zone |
| `C` | Clear current drawing |
| `D` | **Start detection** |

### Tracking Phase
| Key | Action |
|:--|:--|
| `H` | Toggle motion heatmap overlay |
| `Q` | Quit and release camera |

---

## 🏗️ Architecture

The pipeline is organized as a seven-stage sequential processing graph:

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│ 1. Frame │───▶│ 2. YOLO  │───▶│ 3. IoU   │───▶│ 4. Zone  │
│ Capture  │    │ Detect   │    │ Tracker  │    │ Analytics│
│ 640×480  │    │ 3.2M     │    │ Match    │    │ Ray-Cast │
└──────────┘    └──────────┘    └──────────┘    └────┬─────┘
                                                     │
                    ┌────────────────────────────────┘
                    ▼
┌──────────┐    ┌──────────┐    ┌──────────┐
│ 5. Speed │───▶│ 6. Heat  │───▶│ 7. Dash  │
│ Estimate │    │ map Acc. │    │ Render   │
│ px→m/s   │    │ float32  │    │ 300px    │
└──────────┘    └──────────┘    └──────────┘
```

### Core Algorithms

**IoU Association** — Matching detections across frames:
```
IoU(A, B) = |A ∩ B| / |A ∪ B|    threshold ≥ 0.3 → match
```

**Speed Calibration** — Dynamic pixel-to-metre conversion:
```
speed (m/s) = (pixel_displacement / Δt) / (bbox_height / 1.7m)
```

---

## 📊 Benchmarks

Three edge-suitable architectures evaluated on identical CPU hardware at 640×480 resolution:

| Metric | YOLOv8-Nano 🏆 | YOLOv8-Small | MobileNetV2 SSD |
|:--|:--:|:--:|:--:|
| **Parameters** | 3.2M | 11.2M | 4.3M |
| **Avg FPS (CPU)** | **24.5** | 12.3 | 28.1 |
| **Inference Latency** | **40.8 ms** | 81.3 ms | 35.5 ms |
| **Detection Precision** | **84.2%** | 87.5% | 71.0% |
| **Peak RAM** | **185 MB** | 410 MB | 160 MB |
| **≥20 FPS?** | ✅ | ❌ | ✅ |
| **≥80% Precision?** | ✅ | ✅ | ❌ |

> **YOLOv8-Nano** is the only architecture that simultaneously satisfies both the real-time (≥20 FPS) and precision (≥80%) requirements.

### Robustness Under Varying Conditions

| Condition | Illuminance | Detection Rate | False Positives |
|:--|:--|:--:|:--:|
| ☀️ Office Lighting | 300+ Lux | **100%** (20/20) | 0 |
| 🌙 Low Light | < 30 Lux | **80%** (16/20) | 0 |
| 🔆 Backlit | ~150 Lux | **90%** (18/20) | 1 |

### Tracking Scalability

| Condition | Result |
|:--|:--|
| Minor path intersections | **0% ID switches** |
| Full occlusion (>20 frames) | 100% ID reset (documented) |
| 1 person → 3+ persons | Latency increase: **+9.1%** (linear) |

---

## 📁 Project Structure

```
Edge-VCA/
├── demo2.py              # Complete VCA pipeline (~535 lines)
├── index.html            # GitHub Pages showcase website
├── yolov8n.pt            # YOLOv8-Nano weights (~6 MB)
├── requirements.txt      # Python dependencies
├── btp_presentation.tex  # LaTeX Beamer presentation
└── README.md             # This file
```

### Code Architecture

| Class / Function | Responsibility |
|:--|:--|
| `CentroidTracker` | IoU-based association, persistent IDs, track pruning |
| `Zone` | Polygon representation, point-in-polygon, dwell timing |
| `AlertLog` | Timestamped event deque with configurable max length |
| `ZoneDrawer` | Mouse callback handler for interactive zone capture |
| `draw_dashboard()` | Composites the 300px analytics panel |
| `main()` | Orchestrates two-phase loop (setup → tracking) |

---

## ⚠️ Known Limitations

| Limitation | Impact | Mitigation Path |
|:--|:--|:--|
| **Occlusion ID loss** | Track drops after 20 frames hidden; new ID on re-entry | DeepSORT with ReID embeddings |
| **Speed under partial occlusion** | Truncated bbox → overestimated speed | Kalman-filtered speed smoothing |
| **Perspective distortion** | Calibration accurate at ~one characteristic depth | Homography transformation |
| **Low-light detection** | 80% rate below 30 Lux (DLOT spec: 10 Lux) | IR-enhanced preprocessing |
| **Single camera** | No cross-camera identity matching | Multi-camera fusion pipeline |

---

## 🔮 Future Work

- **DeepSORT + ReID**: Maintain identity through full occlusion via appearance embeddings (e.g., OSNet)
- **Homography Calibration**: Ground-plane reference markers for perspective-corrected speed at all depths
- **Multi-Camera Fusion**: Threaded inference pipelines with cross-camera identity resolution
- **Web Dashboard**: Flask + WebSocket streaming for remote browser-based monitoring
- **INT8 Quantisation**: TensorRT / ONNX Runtime for further latency reduction on NPU hardware

---

## 📚 References

1. Redmon, J. et al. (2016). *You Only Look Once: Unified, Real-Time Object Detection.* CVPR 2016.
2. Jocher, G. et al. (2023). *Ultralytics YOLOv8.* [github.com/ultralytics](https://github.com/ultralytics/ultralytics)
3. Bewley, A. et al. (2016). *Simple Online and Realtime Tracking.* ICIP 2016.
4. Wojke, N. et al. (2017). *Simple Online and Realtime Tracking with a Deep Association Metric.* ICIP 2017.
5. Howard, A. G. et al. (2017). *MobileNets: Efficient CNNs for Mobile Vision Applications.* arXiv:1704.04861.
6. VCA Technology Ltd. (2023). *DLOT Deep Learning Object Tracking — Product Documentation.*
7. Bradski, G. (2000). *The OpenCV Library.* Dr. Dobb's Journal.

---

## 👤 Author

**Eishaan Khatri**
- B.Tech, Mathematics & Computing — 8th Semester
- Rajiv Gandhi Institute of Petroleum Technology (RGIPT)
- Roll No: 22MC3014

**Supervisor:** Dr. Rohit Bansal
**Internship Host:** Proscend Communications India Pvt. Ltd.

---

<p align="center">
  <sub>Built with ❤️ as a Bachelor's Thesis Project at RGIPT · 2026</sub>
</p>
