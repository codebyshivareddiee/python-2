# Advanced Real-Time Emergency Detection System

A sophisticated Python-based real-time object detection system using YOLOv8 for emergency situation monitoring.

## 🚀 Features

### **Advanced Detection Capabilities:**
- **Stampede Detection**: Person count + motion analysis
- **Fire Detection**: Research-based multi-color analysis + flame flicker detection
- **Smoke Detection**: Gray area detection + temporal analysis
- **Running Detection**: Person tracking + speed calculation
- **Fallen Person Detection**: Aspect ratio analysis
- **Medical Emergency Detection**: Gesture and pose analysis

### **Sophisticated Heuristics:**
- **Optical Flow Motion Detection**: Real-time motion magnitude calculation
- **Person Tracking**: Cross-frame person association with speed calculation
- **Temporal Analysis**: 5-second rolling window with 2+ frame requirement
- **Color-Based Detection**: HSV analysis for fire/smoke detection
- **Heuristic Confidence Scoring**: Normalized confidence based on detection strength

## 📁 Project Structure

```
python/
├── advanced_detection.py    # Main detection system
├── detection_config.py      # Configuration settings
├── requirements.txt         # Python dependencies
├── README.md              # This file
├── yolov8n.pt             # YOLOv8 model file
└── activity_log.jsonl     # Detection logs (generated)
```

## 🛠️ Installation

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download YOLOv8 Model:**
   ```bash
   # The yolov8n.pt file should be in the project directory
   ```

## 🎯 Usage

### **Run Advanced Detection:**
```bash
python advanced_detection.py
```

### **Features:**
- **Real-time video processing** with bounding boxes
- **JSON logging** every second to console and file
- **Temporal filtering** to reduce false alarms
- **Motion analysis** for stampede detection
- **Person tracking** for running detection
- **Color analysis** for fire/smoke detection

## 📊 Output Format

The system generates structured JSON logs:

```json
{
  "timestamp": "2025-08-01 22:58:28",
  "events": {
    "fire": { "confidence": 0.0, "status": "not_detected" },
    "smoke": { "confidence": 0.416, "status": "detected" },
    "running": { "confidence": 1.0, "status": "detected" },
    "fallen": { "confidence": 0.615, "status": "detected" },
    "medical emergency": { "confidence": 0.0, "status": "not_detected" },
    "stampede": { "confidence": 0.0, "status": "not_detected" }
  }
}
```

## 🔧 Configuration

Edit `detection_config.py` to customize:
- Detection thresholds
- Temporal analysis settings
- Tracking parameters
- Optical flow settings
- Heuristic rules

## 🎥 Visual Features

- **Real-time video window** with detection overlays
- **Motion visualization** showing optical flow
- **Tracking display** with person trajectories
- **Confidence indicators** for each detection type
- **FPS counter** and performance metrics

## 🚨 Emergency Detection Logic

### **Stampede Detection:**
```python
if person_count > 20 and motion_level > 2.0:
    stampede = True
```

### **Running Detection:**
```python
if speed > 1.5 m/s:
    running = True
```

### **Fallen Detection:**
```python
if aspect_ratio > 1.8:
    fallen = True
```

### **Fire/Smoke Detection:**
```python
# Multi-color range analysis
if (red_orange_detected or yellow_orange_detected or bright_red_detected) and confidence > 0.5:
    fire = True

# Flame flicker validation
if flicker_score > 0.3:
    fire_confidence += 0.2

# Research-based validation
if color_distribution_valid and shape_analysis_valid and area_ratio_valid:
    fire = True
```

## 📈 Performance

- **Real-time processing** at 30 FPS
- **Temporal filtering** reduces false alarms
- **Memory efficient** tracking system
- **Robust error handling** for camera issues

## 🔍 Troubleshooting

1. **Camera Issues**: The system automatically finds working cameras
2. **Model Loading**: Ensure `yolov8n.pt` is in the project directory
3. **Dependencies**: Install all requirements from `requirements.txt`

## 📝 Logs

Detection logs are saved to:
- **Console output**: Real-time JSON logs
- **File**: `activity_log.jsonl` (one JSON per line)

## 🎯 Advanced Features

- **Optical Flow Analysis**: Motion magnitude calculation
- **Person Tracking**: Cross-frame person association
- **Temporal Analysis**: 5-second rolling window
- **Color-Based Detection**: HSV analysis for fire/smoke
- **Heuristic Confidence**: Normalized scoring system

---

**Press 'q' to quit the detection system** 