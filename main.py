import os
import cv2
import numpy as np
import requests
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
from datetime import datetime

app = Flask(__name__)

# --- CONFIGURATION ---
# PASTE YOUR MICROMIND API URL HERE (The one ending in /prediction/...)
MICROMIND_API_URL = "https://training.aimicromind.com/api/v1/prediction/4b239b51-0602-4846-8f1f-dcef61406f92"

# GLOBAL SETTINGS (Controlled by MicroMind Agent later)
current_settings = {
    "target_class_id": 0,      # 0 = person
    "target_label": "person",
    "confidence": 0.5,
    "status": "ARMED"
}

# Load AI Model (Runs once when server starts)
print("--- Loading AI Model... ---")
model = YOLO('yolov8n.pt')
print("✅ Model Loaded.")

@app.route('/')
def index():
    """Serves the webpage to the user."""
    return render_template('index.html')

@app.route('/process_frame', methods=['POST'])
def process_frame():
    """Receives an image frame from the browser, runs AI, and returns results."""
    
    if current_settings['status'] == 'DISARMED':
        return jsonify({"status": "DISARMED", "detections": []})

    try:
        # 1. Get Image from Request
        file = request.files['image'].read()
        npimg = np.frombuffer(file, np.uint8)
        img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        # 2. Run YOLO AI
        results = model(img, verbose=False)
        
        detected = False
        detections_list = []

        # 3. Analyze Results
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                # Check against current settings
                if cls_id == current_settings['target_class_id'] and conf > current_settings['confidence']:
                    detected = True
                    detections_list.append({
                        "label": current_settings['target_label'],
                        "confidence": round(conf, 2),
                        "bbox": box.xyxy[0].tolist()
                    })

        # 4. Alert MicroMind (Fire and Forget)
        if detected:
            print(f"🚨 THREAT: {current_settings['target_label']} detected!")
            
            alert_msg = (f"ALERT: {current_settings['target_label']} detected.\n"
                         f"Source: Cloud Web Cam\n"
                         f"Confidence: {detections_list[0]['confidence']}")
            
            try:
                # Send alert to Agent (Timeout is short to keep video smooth)
                requests.post(MICROMIND_API_URL, json={"question": alert_msg}, timeout=0.5)
            except:
                pass 

        return jsonify({
            "status": "ARMED",
            "target": current_settings['target_label'],
            "detections": detections_list
        })

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/update_settings', methods=['POST'])
def update_settings():
    """Endpoint for MicroMind Agent to change settings."""
    data = request.json
    
    # Simple mapping for demo
    label_map = {'person': 0, 'car': 2, 'cell phone': 67, 'bottle': 39}

    if 'label' in data:
        new_label = data['label'].lower()
        if new_label in label_map:
            current_settings['target_label'] = new_label
            current_settings['target_class_id'] = label_map[new_label]
    
    if 'confidence' in data:
        current_settings['confidence'] = float(data['confidence'])
        
    if 'status' in data:
        current_settings['status'] = data['status'].upper()

    return jsonify({"status": "success", "current_state": current_settings})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get("PORT", 5000)))