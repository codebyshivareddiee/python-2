#!/usr/bin/env python3
"""
Multi-Modal Detection System
Combines YOLO + Pose + Fire/Smoke + Crowd + Audio detection
"""

import cv2
import json
import time
import datetime
import numpy as np
from ultralytics import YOLO
import threading
from collections import deque

# Import specialized detection modules
from pose_detection import PoseDetector
from fire_smoke_detection import FireSmokeDetector
from crowd_density_detection import CrowdDensityDetector
from audio_detection import AudioDetector

class MultiModalDetectionSystem:
    """Comprehensive multi-modal emergency detection system"""
    
    def __init__(self):
        # Initialize YOLO model
        self.yolo_model = YOLO("yolov8n.pt")
        
        # Initialize specialized detectors
        self.pose_detector = PoseDetector()
        self.fire_smoke_detector = FireSmokeDetector()
        self.crowd_detector = CrowdDensityDetector()
        self.audio_detector = AudioDetector()
        
        # System parameters
        self.running = False
        self.log_interval = 1.0  # Log every second
        
        # Detection history
        self.detection_history = {
            "stampede": {"confidence": 0.0, "status": "not_detected"},
            "running": {"confidence": 0.0, "status": "not_detected"},
            "fallen": {"confidence": 0.0, "status": "not_detected"},
            "fire": {"confidence": 0.0, "status": "not_detected"},
            "smoke": {"confidence": 0.0, "status": "not_detected"},
            "medical emergency": {"confidence": 0.0, "status": "not_detected"}
        }
        
        # Multi-modal fusion weights
        self.fusion_weights = {
            'yolo': 0.3,
            'pose': 0.2,
            'fire_smoke': 0.2,
            'crowd': 0.2,
            'audio': 0.1
        }
        
        # Temporal analysis
        self.temporal_window = deque(maxlen=10)
        
    def extract_person_bboxes(self, yolo_results):
        """Extract person bounding boxes from YOLO results"""
        person_bboxes = []
        
        if yolo_results and len(yolo_results) > 0:
            result = yolo_results[0]
            if result.boxes is not None:
                for box in result.boxes:
                    if box.conf is not None and box.cls is not None:
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        
                        # Filter for person class (class_id 0 in COCO dataset)
                        if class_id == 0 and confidence >= 0.3:
                            bbox = box.xyxy[0].cpu().numpy()
                            person_bboxes.append(bbox)
        
        return person_bboxes
    
    def fuse_detections(self, yolo_results, pose_results, fire_smoke_results, 
                       crowd_results, audio_results, person_bboxes):
        """Fuse results from all detection modules"""
        fused_results = {}
        
        # 1. Stampede Detection (Crowd + Audio)
        stampede_score = 0.0
        if crowd_results['stampede_detected']:
            stampede_score += crowd_results['stampede_confidence'] * self.fusion_weights['crowd']
        if audio_results['panic']['detected']:
            stampede_score += audio_results['panic']['confidence'] * self.fusion_weights['audio']
        
        fused_results['stampede'] = {
            'detected': stampede_score > 0.4,
            'confidence': min(stampede_score, 1.0),
            'sources': {
                'crowd': crowd_results['stampede_detected'],
                'audio': audio_results['panic']['detected']
            }
        }
        
        # 2. Medical Emergency Detection (Pose + Audio)
        medical_score = 0.0
        if pose_results:
            for pose_result in pose_results:
                if pose_result['emergency_detected']:
                    medical_score += pose_result['confidence'] * self.fusion_weights['pose']
        if audio_results['distress']['detected']:
            medical_score += audio_results['distress']['confidence'] * self.fusion_weights['audio']
        
        fused_results['medical emergency'] = {
            'detected': medical_score > 0.3,
            'confidence': min(medical_score, 1.0),
            'sources': {
                'pose': len([r for r in pose_results if r['emergency_detected']]) > 0,
                'audio': audio_results['distress']['detected']
            }
        }
        
        # 3. Fire Detection (Fire/Smoke + Audio)
        fire_score = 0.0
        if fire_smoke_results['fire_detected']:
            fire_score += fire_smoke_results['max_fire_confidence'] * self.fusion_weights['fire_smoke']
        if audio_results['fire']['detected']:
            fire_score += audio_results['fire']['confidence'] * self.fusion_weights['audio']
        
        fused_results['fire'] = {
            'detected': fire_score > 0.4,
            'confidence': min(fire_score, 1.0),
            'sources': {
                'visual': fire_smoke_results['fire_detected'],
                'audio': audio_results['fire']['detected']
            }
        }
        
        # 4. Smoke Detection (Fire/Smoke only)
        smoke_score = fire_smoke_results['max_smoke_confidence'] * self.fusion_weights['fire_smoke']
        fused_results['smoke'] = {
            'detected': smoke_score > 0.4,
            'confidence': min(smoke_score, 1.0),
            'sources': {
                'visual': fire_smoke_results['smoke_detected']
            }
        }
        
        # 5. Running Detection (YOLO + Motion)
        running_score = 0.0
        motion_level = crowd_results.get('motion_level', 0)
        if len(person_bboxes) > 0:
            # Simple running detection based on motion
            running_score = min(motion_level / 2.0, 1.0) * self.fusion_weights['yolo']
        
        fused_results['running'] = {
            'detected': running_score > 0.3,
            'confidence': min(running_score, 1.0),
            'sources': {
                'motion': motion_level > 1.0
            }
        }
        
        # 6. Fallen Detection (Pose + YOLO)
        fallen_score = 0.0
        if pose_results:
            for pose_result in pose_results:
                if pose_result['emergency_type'] in ['lying_down', 'collapsed']:
                    fallen_score += pose_result['confidence'] * self.fusion_weights['pose']
        
        fused_results['fallen'] = {
            'detected': fallen_score > 0.3,
            'confidence': min(fallen_score, 1.0),
            'sources': {
                'pose': fallen_score > 0
            }
        }
        
        return fused_results
    
    def process_frame(self, frame):
        """Process a single frame with all detection modules"""
        # 1. YOLO Detection
        yolo_results = self.yolo_model(frame, verbose=False)
        person_bboxes = self.extract_person_bboxes(yolo_results)
        
        # 2. Pose Detection
        pose_results = self.pose_detector.process_frame(frame, person_bboxes)
        
        # 3. Fire/Smoke Detection
        fire_smoke_results = self.fire_smoke_detector.process_frame(frame)
        
        # 4. Crowd Density Detection
        crowd_results = self.crowd_detector.process_frame(frame, person_bboxes)
        
        # 5. Audio Detection (get latest results)
        audio_results = self.audio_detector.get_latest_audio_results()
        
        # 6. Fuse all detections
        fused_results = self.fuse_detections(
            yolo_results, pose_results, fire_smoke_results, 
            crowd_results, audio_results, person_bboxes
        )
        
        # 7. Update detection history
        for event_type, result in fused_results.items():
            self.detection_history[event_type] = {
                'confidence': float(result['confidence']),
                'status': 'detected' if result['detected'] else 'not_detected'
            }
        
        # 8. Store for temporal analysis
        self.temporal_window.append(fused_results)
        
        return {
            'yolo_results': yolo_results,
            'pose_results': pose_results,
            'fire_smoke_results': fire_smoke_results,
            'crowd_results': crowd_results,
            'audio_results': audio_results,
            'fused_results': fused_results,
            'person_bboxes': person_bboxes
        }
    
    def draw_annotations(self, frame, results):
        """Draw all detection annotations on frame"""
        annotated_frame = frame.copy()
        
        # Draw YOLO detections
        if results['yolo_results']:
            annotated_frame = results['yolo_results'][0].plot()
        
        # Draw pose analysis
        if results['pose_results']:
            annotated_frame = self.pose_detector.draw_pose_analysis(annotated_frame, results['pose_results'])
        
        # Draw fire/smoke detections
        if results['fire_smoke_results']:
            annotated_frame = self.fire_smoke_detector.draw_detections(annotated_frame, results['fire_smoke_results'])
        
        # Draw crowd analysis
        if results['crowd_results']:
            annotated_frame = self.crowd_detector.draw_crowd_analysis(annotated_frame, results['crowd_results'])
        
        # Draw multi-modal fusion results
        self.draw_fusion_results(annotated_frame, results['fused_results'])
        
        return annotated_frame
    
    def draw_fusion_results(self, frame, fused_results):
        """Draw fusion results on frame"""
        y_offset = 200
        
        # Draw fusion summary
        cv2.putText(frame, "MULTI-MODAL DETECTION", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        for i, (event_type, result) in enumerate(fused_results.items()):
            color = (0, 255, 0) if result['detected'] else (128, 128, 128)
            status = "DETECTED" if result['detected'] else "CLEAR"
            
            text = f"{event_type.upper()}: {status} ({result['confidence']:.2f})"
            cv2.putText(frame, text, (10, y_offset + 30 + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    def start_audio_detection(self):
        """Start audio detection in background"""
        try:
            self.audio_detector.start_audio_detection()
        except Exception as e:
            print(f"Warning: Audio detection not available: {e}")
    
    def stop_audio_detection(self):
        """Stop audio detection"""
        try:
            self.audio_detector.stop_audio_stream()
        except Exception as e:
            print(f"Warning: Error stopping audio detection: {e}")
    
    def convert_numpy_types(self, obj):
        """Convert numpy types to Python types for JSON serialization"""
        if isinstance(obj, dict):
            return {key: self.convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self.convert_numpy_types(item) for item in obj]
        elif hasattr(obj, 'dtype'):  # numpy array or scalar
            return float(obj)
        else:
            return obj

    def create_log_entry(self, results):
        """Create comprehensive log entry"""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        log_entry = {
            "timestamp": timestamp,
            "detection_modules": {
                "yolo": {
                    "person_count": len(results['person_bboxes']),
                    "detections": len(results['yolo_results'][0].boxes) if results['yolo_results'] else 0
                },
                "pose": {
                    "emergency_count": len([r for r in results['pose_results'] if r['emergency_detected']]),
                    "total_analyzed": len(results['pose_results'])
                },
                "fire_smoke": {
                    "fire_regions": len(results['fire_smoke_results']['fire_regions']),
                    "smoke_regions": len(results['fire_smoke_results']['smoke_regions'])
                },
                "crowd": {
                    "stampede_detected": results['crowd_results']['stampede_detected'],
                    "motion_level": results['crowd_results']['motion_level'],
                    "density_score": results['crowd_results']['density_score']
                },
                "audio": {
                    "distress_detected": results['audio_results']['distress']['detected'],
                    "fire_detected": results['audio_results']['fire']['detected'],
                    "panic_detected": results['audio_results']['panic']['detected']
                }
            },
            "fused_events": self.detection_history.copy(),
            "system_status": {
                "modules_active": 5,
                "fusion_weights": self.fusion_weights,
                "temporal_window_size": len(self.temporal_window)
            }
        }
        
        # Convert numpy types to Python types for JSON serialization
        log_entry = self.convert_numpy_types(log_entry)
        
        return log_entry

def main():
    """Main function for multi-modal detection system"""
    print("🚀 Starting Multi-Modal Detection System")
    print("=" * 50)
    print("Modules:")
    print("✅ YOLO + Pose Estimation (Medical Emergency)")
    print("✅ YOLO + Fire/Smoke Detection (CNN)")
    print("✅ YOLO + Crowd Density (Stampede)")
    print("✅ YOLO + Audio Classification (Distress)")
    print("✅ Multi-Modal Fusion")
    
    # Initialize system
    system = MultiModalDetectionSystem()
    
    # Start audio detection
    system.start_audio_detection()
    
    # Initialize camera
    print("\n🔍 Please select camera source:")
    print("Local cameras: 0, 1, 2")
    print("IP cameras: Enter URL (e.g., http://192.168.0.101:4747/video)")
    
    while True:
        try:
            camera_input = input("Enter camera source: ").strip()
            
            if camera_input.isdigit():
                camera_source = int(camera_input)
                if camera_source in [0, 1, 2]:
                    break
                else:
                    print("❌ Please enter 0, 1, or 2 for local cameras")
            else:
                # Assume IP camera
                camera_source = camera_input
                break
        except ValueError:
            print("❌ Please enter a valid camera source")
    
    # Initialize video capture
    cap = cv2.VideoCapture(camera_source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print(f"❌ Could not open camera {camera_source}")
        return
    
    print(f"✅ Camera {camera_source} initialized")
    print("🎥 Multi-modal detection started!")
    print("Press 'q' to quit")
    
    system.running = True
    last_log_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame with all detection modules
            results = system.process_frame(frame)
            
            # Draw annotations
            annotated_frame = system.draw_annotations(frame, results)
            
            # Show video
            cv2.imshow('Multi-Modal Detection System', annotated_frame)
            
            # Log every second
            current_time = time.time()
            if current_time - last_log_time >= system.log_interval:
                log_entry = system.create_log_entry(results)
                print(json.dumps(log_entry, indent=2))
                
                # Save to file
                try:
                    with open("multimodal_activity_log.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(log_entry) + '\n')
                except Exception as e:
                    print(f"Error writing to log file: {e}")
                
                last_log_time = current_time
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\n⏹️  Detection stopped by user")
    finally:
        system.running = False
        system.stop_audio_detection()
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Multi-modal detection system stopped")

if __name__ == "__main__":
    main() 