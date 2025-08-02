"""
Configuration file for real-time object detection
"""

# Target classes for detection
TARGET_CLASSES = [
    "fire",
    "smoke", 
    "running",
    "fallen",
    "medical emergency",
    "stampede"
]

# Confidence threshold for detection
DEFAULT_CONFIDENCE_THRESHOLD = 0.3

# Logging interval in seconds
LOG_INTERVAL = 1.0

# Video settings
DEFAULT_VIDEO_SOURCE = "0"  # 0 for webcam
DEFAULT_MODEL_PATH = "yolov8n.pt"

# Custom class mapping for YOLOv8 COCO classes to our target classes
# This is a simplified mapping - for production, you'd need a custom trained model
CLASS_MAPPING = {
    # Person-related detections
    0: "fallen",      # person - could be fallen or running
    
    # Vehicle movements (running/movement indicators)
    1: "running",     # bicycle
    2: "running",     # car
    3: "running",     # motorcycle
    4: "running",     # airplane
    5: "running",     # bus
    6: "running",     # train
    7: "running",     # truck
    
    # Objects that could indicate fallen state
    8: "fallen",      # boat
    9: "fallen",      # traffic light
    10: "fallen",     # fire hydrant
    11: "fallen",     # stop sign
    12: "fallen",     # parking meter
    13: "fallen",     # bench
    14: "fallen",     # bird
    15: "fallen",     # cat
    16: "fallen",     # dog
    17: "fallen",     # horse
    18: "fallen",     # sheep
    19: "fallen",     # cow
    20: "fallen",     # elephant
    21: "fallen",     # bear
    22: "fallen",     # zebra
    23: "fallen",     # giraffe
    
    # Personal items that could indicate medical emergency
    24: "medical emergency",  # backpack
    25: "medical emergency",  # umbrella
    26: "medical emergency",  # handbag
    27: "medical emergency",  # tie
    28: "medical emergency",  # suitcase
    29: "medical emergency",  # frisbee
    30: "medical emergency",  # skis
    31: "medical emergency",  # snowboard
    32: "medical emergency",  # sports ball
    33: "medical emergency",  # kite
    34: "medical emergency",  # baseball bat
    35: "medical emergency",  # baseball glove
    36: "medical emergency",  # skateboard
    37: "medical emergency",  # surfboard
    38: "medical emergency",  # tennis racket
    
    # Kitchen items that could indicate fire/smoke
    39: "fallen",     # bottle
    40: "fallen",     # wine glass
    41: "fallen",     # cup
    42: "fallen",     # fork
    43: "fallen",     # knife
    44: "fallen",     # spoon
    45: "fallen",     # bowl
    46: "fallen",     # banana
    47: "fallen",     # apple
    48: "fallen",     # sandwich
    49: "fallen",     # orange
    50: "fallen",     # broccoli
    51: "fallen",     # carrot
    52: "fallen",     # hot dog
    53: "fallen",     # pizza
    54: "fallen",     # donut
    55: "fallen",     # cake
    
    # Furniture that could indicate fallen state
    56: "fallen",     # chair
    57: "fallen",     # couch
    58: "fallen",     # potted plant
    59: "fallen",     # bed
    60: "fallen",     # dining table
    61: "fallen",     # toilet
    62: "fallen",     # tv
    63: "fallen",     # laptop
    64: "fallen",     # mouse
    65: "fallen",     # remote
    66: "fallen",     # keyboard
    67: "fallen",     # cell phone
    
    # Kitchen appliances that could indicate fire/smoke
    68: "fire",       # microwave
    69: "fire",       # oven
    70: "fire",       # toaster
    71: "fallen",     # sink
    72: "fallen",     # refrigerator
    
    # Other objects
    73: "fallen",     # book
    74: "fallen",     # clock
    75: "fallen",     # vase
    76: "fallen",     # scissors
    77: "fallen",     # teddy bear
    78: "fallen",     # hair drier
    79: "fallen",     # toothbrush
}

# Emergency detection settings
EMERGENCY_SETTINGS = {
    "fire": {
        "min_confidence": 0.4,
        "description": "Fire detection"
    },
    "smoke": {
        "min_confidence": 0.4,
        "description": "Smoke detection"
    },
    "running": {
        "min_confidence": 0.3,
        "description": "Movement/running detection"
    },
    "fallen": {
        "min_confidence": 0.3,
        "description": "Fallen person/object detection"
    },
    "medical emergency": {
        "min_confidence": 0.5,
        "description": "Medical emergency indicators"
    },
    "stampede": {
        "min_confidence": 0.6,
        "description": "Crowd stampede detection"
    }
}

# Log file settings
LOG_SETTINGS = {
    "filename": "activity_log.jsonl",
    "max_file_size_mb": 100,
    "backup_count": 5
}

# Video display settings
DISPLAY_SETTINGS = {
    "window_name": "Real-time Detection",
    "show_fps": True,
    "show_confidence": True,
    "show_class_names": True
} 