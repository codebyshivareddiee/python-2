# Multi-Modal Emergency Detection System

A comprehensive real-time emergency detection system that combines multiple AI/ML approaches for robust detection of fire, smoke, medical emergencies, stampedes, and other critical events.

## 🚀 System Overview

This system implements the research-based approach of combining multiple detection modalities:

1. **YOLO + Pose Estimation** - Medical emergency gesture detection
2. **YOLO + Fire/Smoke CNN** - Advanced fire and smoke detection
3. **YOLO + Crowd Density** - Stampede and overcrowding detection
4. **YOLO + Audio Classification** - Distress sound detection
5. **Multi-Modal Fusion** - Intelligent combination of all modalities

## 📁 File Structure

```
├── multimodal_detection_system.py    # Main orchestrator
├── pose_detection.py                 # Medical emergency pose detection
├── fire_smoke_detection.py          # Fire/smoke CNN detection
├── crowd_density_detection.py       # Crowd density and stampede
├── audio_detection.py               # Audio-based emergency detection
├── requirements_multimodal.txt      # All dependencies
├── README_MULTIMODAL.md            # This file
└── yolov8n.pt                      # YOLO model weights
```

## 🎯 Detection Capabilities

### 1. Medical Emergency Detection
- **Pose Analysis**: Lying down, collapsed, raised hands
- **Inactivity Monitoring**: Extended periods of no movement
- **Audio Cues**: Distress sounds, help calls, screams
- **Temporal Analysis**: Consistent pose patterns

### 2. Fire and Smoke Detection
- **CNN Classification**: MobileNetV2-based feature extraction
- **Color Analysis**: Multi-range HSV color detection
- **Texture Analysis**: Edge density and uniformity
- **Flame Flicker**: Temporal intensity variation
- **Audio Validation**: Fire crackling sounds

### 3. Stampede Detection
- **Crowd Density**: Grid-based density mapping
- **Motion Analysis**: Optical flow for movement patterns
- **Spatial Distribution**: Clustering and spread analysis
- **Velocity Analysis**: Individual and group velocities
- **Audio Panic**: Crowd panic sounds

### 4. Running Detection
- **Motion Tracking**: Optical flow analysis
- **Person Detection**: YOLO-based person counting
- **Velocity Calculation**: Movement speed analysis

### 5. Fallen Detection
- **Pose Estimation**: Body orientation analysis
- **Aspect Ratio**: Horizontal vs vertical body position
- **Temporal Consistency**: Sustained fallen pose

## 🔧 Installation

1. **Install Dependencies**:
```bash
pip install -r requirements_multimodal.txt
```

2. **Download YOLO Model** (if not present):
```bash
# The system will automatically download yolov8n.pt if not found
```

3. **Audio Setup** (for audio detection):
```bash
# On Windows:
# Install Visual C++ Build Tools if needed

# On Linux:
sudo apt-get install portaudio19-dev python3-pyaudio

# On macOS:
brew install portaudio
```

## 🚀 Usage

### Basic Usage
```bash
python multimodal_detection_system.py
```

### Camera Selection
The system will prompt you to select a camera:
- **Local cameras**: 0, 1, 2
- **IP cameras**: Enter URL (e.g., `http://192.168.0.101:4747/video`)

### Output
- **Real-time video**: Annotated with all detections
- **JSON logs**: Comprehensive detection results every second
- **Log file**: `multimodal_activity_log.jsonl`

## 📊 Detection Modules

### 1. Pose Detection (`pose_detection.py`)
```python
from pose_detection import PoseDetector

detector = PoseDetector()
results = detector.process_frame(frame, person_bboxes)
```

**Features**:
- MediaPipe pose estimation
- Medical emergency gesture detection
- Lying down, collapsed, raised hands detection
- Inactivity monitoring
- Temporal consistency analysis

### 2. Fire/Smoke Detection (`fire_smoke_detection.py`)
```python
from fire_smoke_detection import FireSmokeDetector

detector = FireSmokeDetector()
results = detector.process_frame(frame)
```

**Features**:
- CNN-based feature extraction (MobileNetV2)
- Multi-color HSV analysis
- Texture-based smoke detection
- Flame flicker analysis
- Temporal validation

### 3. Crowd Density Detection (`crowd_density_detection.py`)
```python
from crowd_density_detection import CrowdDensityDetector

detector = CrowdDensityDetector()
results = detector.process_frame(frame, person_bboxes)
```

**Features**:
- Grid-based density analysis
- Optical flow motion detection
- Spatial distribution analysis
- Velocity and chaotic movement detection
- Multi-criteria stampede detection

### 4. Audio Detection (`audio_detection.py`)
```python
from audio_detection import AudioDetector

detector = AudioDetector()
detector.start_audio_detection()
results = detector.get_latest_audio_results()
```

**Features**:
- Real-time audio analysis
- Distress sound detection
- Fire sound detection
- Crowd panic detection
- Temporal consistency checking

## 🔄 Multi-Modal Fusion

The system intelligently combines results from all modules:

```python
# Fusion weights
fusion_weights = {
    'yolo': 0.3,        # Base object detection
    'pose': 0.2,        # Medical emergency
    'fire_smoke': 0.2,  # Fire/smoke detection
    'crowd': 0.2,       # Crowd analysis
    'audio': 0.1        # Audio validation
}
```

### Fusion Examples:
- **Medical Emergency**: Pose + Audio distress
- **Fire**: Visual CNN + Audio crackling
- **Stampede**: Crowd density + Audio panic
- **Fallen**: Pose analysis + Temporal consistency

## 📈 Performance Features

### Real-time Processing
- **Frame Rate**: 30+ FPS (depending on hardware)
- **Latency**: <100ms detection delay
- **Memory**: Efficient buffer management

### Accuracy Improvements
- **Temporal Analysis**: Reduces false positives
- **Multi-modal Validation**: Cross-verification
- **Confidence Boosting**: Consistent detections
- **Adaptive Thresholds**: Dynamic sensitivity

### Robustness
- **Error Handling**: Graceful module failures
- **Camera Flexibility**: Local + IP cameras
- **Audio Optional**: Works without microphone
- **Modular Design**: Independent module testing

## 📋 JSON Output Format

```json
{
  "timestamp": "2025-08-02 01:20:15",
  "detection_modules": {
    "yolo": {
      "person_count": 3,
      "detections": 5
    },
    "pose": {
      "emergency_count": 1,
      "total_analyzed": 3
    },
    "fire_smoke": {
      "fire_regions": 0,
      "smoke_regions": 0
    },
    "crowd": {
      "stampede_detected": false,
      "motion_level": 1.2,
      "density_score": 0.3
    },
    "audio": {
      "distress_detected": false,
      "fire_detected": false,
      "panic_detected": false
    }
  },
  "fused_events": {
    "stampede": {
      "confidence": 0.0,
      "status": "not_detected"
    },
    "running": {
      "confidence": 0.4,
      "status": "detected"
    },
    "fallen": {
      "confidence": 0.0,
      "status": "not_detected"
    },
    "fire": {
      "confidence": 0.0,
      "status": "not_detected"
    },
    "smoke": {
      "confidence": 0.0,
      "status": "not_detected"
    },
    "medical emergency": {
      "confidence": 0.0,
      "status": "not_detected"
    }
  },
  "system_status": {
    "modules_active": 5,
    "fusion_weights": {...},
    "temporal_window_size": 8
  }
}
```

## 🛠️ Configuration

### Module-Specific Settings

#### Pose Detection
```python
# Medical emergency thresholds
lying_threshold = 0.7
raised_hands_threshold = 0.6
collapsed_threshold = 0.8
inactivity_threshold = 5.0  # seconds
```

#### Fire/Smoke Detection
```python
# Detection thresholds
fire_confidence_threshold = 0.6
smoke_confidence_threshold = 0.7
min_region_size = 100  # pixels
```

#### Crowd Detection
```python
# Stampede thresholds
critical_density_threshold = 0.8
stampede_motion_threshold = 2.0
chaotic_movement_threshold = 0.7
```

#### Audio Detection
```python
# Audio thresholds
distress_threshold = 0.6
fire_sound_threshold = 0.5
crowd_panic_threshold = 0.7
```

## 🔍 Troubleshooting

### Common Issues

1. **Camera Not Found**:
   - Try different camera numbers (0, 1, 2)
   - Check camera permissions
   - Test with IP camera URL

2. **Audio Not Working**:
   - Install PyAudio dependencies
   - Check microphone permissions
   - System will work without audio

3. **Performance Issues**:
   - Reduce frame resolution
   - Disable audio detection
   - Use lighter YOLO model

4. **Import Errors**:
   - Install all requirements
   - Check Python version (3.8+)
   - Verify CUDA installation for GPU

### Performance Optimization

```python
# For better performance:
# 1. Use GPU acceleration
# 2. Reduce frame resolution
# 3. Increase log interval
# 4. Disable unused modules
```

## 🧪 Testing

### Individual Module Testing
```bash
# Test pose detection
python pose_detection.py

# Test fire/smoke detection
python fire_smoke_detection.py

# Test crowd detection
python crowd_density_detection.py

# Test audio detection
python audio_detection.py
```

### System Integration Testing
```bash
# Run full system
python multimodal_detection_system.py
```

## 📚 Research Basis

This system implements research-based approaches:

1. **Multi-modal Fusion**: Combining visual and audio cues
2. **Temporal Analysis**: Reducing false positives
3. **CNN Classification**: Advanced feature extraction
4. **Optical Flow**: Motion pattern analysis
5. **Spatial Distribution**: Crowd behavior analysis

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- **Ultralytics**: YOLOv8 implementation
- **MediaPipe**: Pose estimation
- **TensorFlow**: CNN models
- **OpenCV**: Computer vision
- **PyAudio**: Audio processing

---

**Note**: This system requires appropriate hardware for real-time processing. GPU acceleration is recommended for optimal performance. 