# ♻️ EcoSort AI

> ระบบปัญญาประดิษฐ์เพื่อจำแนก ตรวจสอบคุณภาพ และแนะนำการจัดการขยะรีไซเคิลอย่างอัจฉริยะ

CS461 Final Project — ระบบ AI ที่ใช้ Deep Learning สำหรับตรวจจับขยะ จำแนกประเภท ตรวจสอบคุณภาพ และแนะนำการจัดการขยะ พร้อม Dashboard วิเคราะห์ข้อมูลสำหรับชุมชน

🌐 **Demo:** https://ecosortai.onrender.com

---

## 📋 สารบัญ

1. [ภาพรวมระบบ](#-ภาพรวมระบบ)
2. [โมดูลระบบ](#-โมดูลระบบ)
3. [สถาปัตยกรรม AI](#-สถาปัตยกรรม-ai)
4. [Dataset](#-dataset)
5. [ผลการทดลอง](#-ผลการทดลอง)
6. [โครงสร้างโปรเจกต์](#-โครงสร้างโปรเจกต์)
7. [การติดตั้งและรัน](#-การติดตั้งและรัน)
8. [API Reference](#-api-reference)

---

## 🔍 ภาพรวมระบบ

EcoSort AI แก้ปัญหาการคัดแยกขยะในโรงเรียน ชุมชน และศูนย์รับซื้อวัสดุรีไซเคิล โดย:

- ตรวจจับและจำแนกประเภทขยะจากภาพถ่าย (พลาสติก กระดาษ กระดาษลัง แก้ว โลหะ ขยะทั่วไป)
- ตรวจสอบสภาพขยะว่าสะอาดหรือมีสิ่งปนเปื้อน
- ให้คำแนะนำการจัดการขยะเชิงปฏิบัติ
- วิเคราะห์ข้อมูลและแสดงสถิติผ่าน Dashboard

**กลุ่มผู้ใช้งาน:** โรงเรียน ชุมชน ธนาคารขยะ และศูนย์คัดแยกขยะ

---

## 📦 โมดูลระบบ

| โมดูล | ฟังก์ชัน | เทคโนโลยี |
|-------|---------|----------|
| **1. AI ตรวจจับและจำแนกขยะ** | อัปโหลดภาพ → ตรวจจับ Bounding Box → จำแนกประเภท → แสดงค่าความมั่นใจ | YOLOv8 |
| **2. AI จำแนกประเภทขยะ (CNN)** | จำแนกขยะ 6 ประเภท ด้วย ResNet18 (Accuracy 88.76%) | CNN ResNet18 |
| **3. ระบบแนะนำการจัดการขยะ** | แนะนำถังขยะ → วิธีเตรียมขยะ → การจัดการขยะที่ไม่รีไซเคิลได้ | Rule-based Engine |
| **4. Dashboard วิเคราะห์ข้อมูล** | สถิติตามประเภท → รายวัน/สัปดาห์/เดือน → แนวโน้ม → ส่งออกรายงาน | Chart.js |
| **5. Real-time Camera Scanner** | สแกนขยะสดผ่านเว็บแคม วาด Bounding Box แบบ real-time | WebRTC |
| **6. Gamification & Leaderboard** | สะสมคะแนน รับตราป้าย แข่งขันในตารางอันดับ | User System |
| **7. Carbon Footprint Calculator** | คำนวณ CO₂ ที่ลดได้จากการรีไซเคิล | Rule-based |
| **8. PDF Report Generator** | สร้างรายงาน PDF สำหรับชุมชน/โรงเรียน | reportlab |

---

## 🧠 สถาปัตยกรรม AI

```
ผู้ใช้อัปโหลดภาพขยะ
        │
        ▼
┌─────────────────────┐
│  Model 1: YOLO     │  ตรวจจับวัตถุ + Bounding Box + จำแนกประเภท
│  (YOLOv8n COCO)    │  ผลลัพธ์: ตำแหน่ง, ประเภท, ค่าความมั่นใจ
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Model 2: CNN      │  จำแนกขยะ 6 ประเภท (ResNet18 Transfer Learning)
│  ResNet18          │  Accuracy 88.76% (SGD, lr=0.001)
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Recommendation     │  แนะนำถังขยะ, วิธีเตรียม, การจัดการ
│  Engine             │  Rule-based Knowledge Base
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Web App + Dashboard│  แสดงผล, บันทึก, วิเคราะห์สถิติ, CO₂, PDF
└─────────────────────┘
```

---

## 📊 Dataset

| Dataset | ใช้สำหรับ | จำนวน | แหล่งข้อมูล |
|---------|---------|------|-----------|
| **TrashNet** | Train CNN จำแนกประเภทขยะ 6 ชนิด | 2,527 ภาพ | [github.com/garythung/trashnet](https://github.com/garythung/trashnet) |

### จำนวนภาพแยกตามประเภท

| ประเภท | จำนวน | Train | Val | Test |
|--------|-------|-------|-----|------|
| Cardboard | 403 | 282 | 80 | 41 |
| Glass | 501 | 350 | 100 | 51 |
| Metal | 410 | 287 | 82 | 41 |
| Paper | 594 | 415 | 118 | 61 |
| Plastic | 482 | 337 | 96 | 49 |
| Trash | 137 | 95 | 27 | 15 |
| **รวม** | **2,527** | **1,766 (70%)** | **503 (20%)** | **258 (10%)** |

---

## 🧪 ผลการทดลอง

### Model: ResNet18 (Transfer Learning) — 6-class Waste Classification

| Experiment | Optimizer | Learning Rate | Accuracy | Precision | Recall | F1-Score |
|------------|-----------|--------------|----------|-----------|--------|----------|
| Exp 2 — Baseline | Adam | 0.001 | 86.43% | 85.86% | 84.91% | 84.88% |
| Exp 3 — Optimizer | Adam | 0.001 | 86.82% | 86.53% | 85.84% | 86.46% |
| **Exp 3 — Optimizer** | **SGD ✅ Best** | **0.001** | **88.76%** | **88.68%** | **87.59%** | **88.00%** |
| Exp 4 — Learning Rate | SGD | 0.01 | 87.21% | 86.28% | 86.20% | 86.00% |
| Exp 4 — Learning Rate | SGD | 0.0001 | 77.52% | 65.13% | 68.25% | 66.40% |

### 🏆 Best Model — SGD lr=0.001
- **Test Accuracy: 88.76%** (เป้าหมาย ≥ 80% ✅)
- Best Val Accuracy: 94.04% (epoch 30)
- Dropout: 0.5, Early Stopping patience: 10

### ข้อสรุป
- SGD ให้ผลดีกว่า Adam บน TrashNet dataset
- lr=0.001 เหมาะที่สุด (lr=0.0001 ต่ำเกินทำให้ accuracy ตกต่ำกว่า 80%)
- Dropout=0.5 + Early Stopping ช่วยป้องกัน overfitting ได้ดี

### กราฟผลการทดลอง
อยู่ที่ `training/plots/`:
- `exp2_training_curve.png` — Loss & Accuracy curve (Baseline)
- `exp3_optimizer_comparison.png` — Adam vs SGD bar chart
- `exp3_val_acc_curves.png` — Val accuracy ทั้งสอง optimizer
- `exp4_lr_comparison.png` — เปรียบเทียบ Learning Rate
- `confusion_matrix_best.png` — Confusion Matrix (Best Model)
- `summary_all_experiments.png` — สรุปทุก Experiment

---

## 📁 โครงสร้างโปรเจกต์

```
EcoSortAI/
├── app.py                          # Flask application (main entry point)
├── config.py                       # Configuration (DB, model paths, categories)
├── requirements.txt                # Python dependencies
├── gunicorn.conf.py                # Gunicorn config สำหรับ Render
├── .python-version                 # Python 3.11 (สำหรับ deploy)
├── README.md
│
├── models/                         # AI + Database models
│   ├── waste_detection.py          # YOLO object detection wrapper
│   ├── quality_classifier.py       # CNN quality classifier (heuristic fallback)
│   ├── recommendation.py           # Rule-based recommendation engine
│   ├── carbon_footprint.py         # CO₂ savings calculator
│   ├── gamification.py             # Points & badges system
│   ├── prediction.py               # Time series predictor
│   ├── database.py                 # SQLAlchemy models
│   └── weights/                    # Trained model weights (ไม่ถูก track ใน git)
│
├── training/                       # Training scripts & results
│   ├── train_waste_classifier.py   # CNN training script (ใช้จริง)
│   ├── train_yolo.py               # YOLO training script
│   ├── train_cnn.py                # CNN clean/contaminated training
│   ├── prepare_dataset.py          # Dataset preparation
│   ├── plot_results.py             # สร้างกราฟผลการทดลอง
│   ├── results/                    # JSON results + .pth weights
│   └── plots/                      # กราฟทั้งหมด (PNG)
│
├── data/
│   ├── ecosort.db                  # SQLite database (auto-created)
│   ├── recycling_points.csv        # จุดทิ้งขยะ
│   └── waste_cnn_dataset/          # TrashNet split (train/val/test)
│
├── templates/                      # Jinja2 HTML templates
│   ├── base.html
│   ├── index.html                  # Home page
│   ├── scanner.html                # AI Scanner
│   ├── live_scan.html              # Real-time Camera Scanner
│   ├── dashboard.html              # Analytics Dashboard
│   ├── about.html                  # เกี่ยวกับโครงงาน + ผลการทดลอง
│   ├── leaderboard.html            # Leaderboard
│   ├── profile.html                # User profile
│   ├── waste_planner.html          # Smart Waste Planner
│   ├── waste_recovery.html         # Waste Recovery Center
│   └── recycling_map.html          # แผนที่จุดรีไซเคิล
│
└── static/
    ├── css/style.css
    ├── js/
    │   ├── scanner.js
    │   ├── live_scan.js
    │   ├── dashboard.js
    │   ├── waste_planner.js
    │   ├── waste_recovery.js
    │   └── recycling_map.js
    └── uploads/                    # รูปที่อัปโหลด (auto-created)
```

---

## 🚀 การติดตั้งและรัน

### ข้อกำหนด
- Python 3.11+
- pip

### ติดตั้ง dependencies

```bash
pip install -r requirements.txt
```

### รันแอปพลิเคชัน

```bash
python app.py
```

เปิดเบราว์เซอร์ที่ `http://localhost:5000`

> ระบบทำงานได้ทันทีในโหมด Pre-trained (YOLO COCO + Heuristic CNN)
> หลัง train โมเดลแล้ว ระบบจะโหลด weights ใหม่อัตโนมัติเมื่อ restart

---

## 🎓 การ Train โมเดล

### Train CNN Classifier (ใช้จริง)

```bash
# Baseline (Adam)
python training/train_waste_classifier.py \
  --source /path/to/dataset-resized \
  --optimizer Adam --lr 0.001 --epochs 30

# Best model (SGD)
python training/train_waste_classifier.py \
  --source /path/to/dataset-resized \
  --optimizer SGD --lr 0.001 --epochs 30

# เปรียบเทียบ Optimizer (Exp 3)
python training/train_waste_classifier.py \
  --source /path/to/dataset-resized \
  --compare-optimizers --epochs 30

# สร้างกราฟทั้งหมด
python training/plot_results.py
```

---

## 🔗 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | หน้าแรก |
| GET | `/scanner` | AI Scanner |
| GET | `/live-scan` | Real-time Camera Scanner |
| GET | `/dashboard` | Analytics Dashboard |
| GET | `/about` | เกี่ยวกับโครงงาน + ผลการทดลอง |
| GET | `/leaderboard` | ตารางอันดับ |
| GET | `/profile` | โปรไฟล์ผู้ใช้ (ต้อง login) |
| GET | `/waste-planner` | Smart Waste Planner (ต้อง login) |
| GET | `/waste-recovery` | Waste Recovery Center (ต้อง login) |
| GET | `/recycling-map` | แผนที่จุดรีไซเคิล |
| POST | `/api/scan` | อัปโหลดภาพและประมวลผล AI |
| POST | `/api/scan-live` | สแกนเฟรมจากกล้อง |
| POST | `/api/save` | บันทึกผลการสแกนลงฐานข้อมูล |
| GET | `/api/scans` | ประวัติการสแกน |
| GET | `/api/stats` | สถิติสำหรับ Dashboard |
| GET | `/api/trends` | ข้อมูลแนวโน้ม |
| GET | `/api/export` | ส่งออก CSV |
| GET | `/api/model-status` | สถานะโมเดล AI |
| GET | `/health` | Health check (สำหรับ Render) |

---

## 🛠️ เทคโนโลยี

| ส่วนระบบ | เทคโนโลยี |
|---------|----------|
| AI Object Detection | YOLOv8 (ultralytics) — COCO pretrained |
| AI Image Classification | ResNet18 (PyTorch) — Train บน TrashNet |
| Image Processing | OpenCV |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Dashboard | Chart.js |
| PDF Report | reportlab |
| Live Camera | WebRTC |
| Deploy | Render (gunicorn) |

---

## 📝 License

CS461 Final Project — Educational use
