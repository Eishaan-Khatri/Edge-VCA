import cv2
import numpy as np
import time
from datetime import datetime
from collections import deque
from ultralytics import YOLO

# ==========================================
# CONFIGURATION
# ==========================================
# Define the coordinates of the polygon zone (adjust for your webcam view)
# In this example, it's roughly the middle/bottom of the frame.
# Format: np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], np.int32)
# Here we define a sample size that fits nicely on a standard 640x480 webcam
ZONE_POLYGON = np.array([[150, 150], [490, 150], [490, 450], [150, 450]], np.int32)

LOITERING_THRESHOLD = 5.0  # seconds before considering a track 'loitering'
CROWD_DENSITY_LIMIT = 2    # Number of people inside zone to trigger crowd alert

# ==========================================
# STATE VARIABLES
# ==========================================
# Tracked object metadata
# Format: {track_id: {'in_zone': bool, 'in_time': float, 'dwelled': bool, 'bbox': list}}
tracked_objects = {}  

# Statistics
total_in = 0
total_out = 0
current_inside = 0

# Alert Logging (stores the last 10 alerts)
alerts_log = deque(maxlen=10)

def add_alert(msg):
    timestamp = datetime.now().strftime("%H:%M:%S")
    alerts_log.append(f"[{timestamp}] {msg}")
    print(f"ALERT: {msg}")

def draw_dashboard(frame, fps, latency, panel_width=300):
    """Draws the analytics dashboard on the right side of the frame."""
    h, w = frame.shape[:2]
    
    # Create an empty dashboard panel
    panel = np.zeros((h, panel_width, 3), dtype=np.uint8)
    
    # Header
    cv2.putText(panel, "VCA Edge AI Demo", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.line(panel, (10, 45), (panel_width - 10, 45), (100, 100, 100), 2)
    
    # Performance Stats
    cv2.putText(panel, "Performance", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(panel, f"FPS: {fps:.1f}", (15, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(panel, f"Latency: {latency:.1f} ms", (15, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Analytics
    cv2.putText(panel, "Analytics", (15, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(panel, f"TOTAL IN: {total_in}", (15, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(panel, f"TOTAL OUT: {total_out}", (15, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Highlight inside count in red if there are people
    ins_color = (0, 0, 255) if current_inside > 0 else (255, 255, 255)
    cv2.putText(panel, f"NOW INSIDE: {current_inside}", (15, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ins_color, 2)
    
    # Alerts Log
    cv2.putText(panel, "Event Log", (15, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.line(panel, (10, 335), (panel_width - 10, 335), (100, 100, 100), 1)
    
    y_offset = 360
    for alert in list(alerts_log)[::-1]: # Show most recent first
        # Format the log text to fit
        cv2.putText(panel, alert, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
        y_offset += 25
        
    return panel

def main():
    global total_in, total_out, current_inside
    
    print("[INFO] Loading YOLOv8n object detection model...")
    # Load the smallest, fastest model for edge deployment
    model = YOLO("yolov8n.pt") 
    
    cap = cv2.VideoCapture(0) # 0 is usually the built-in webcam
    
    if not cap.isOpened():
        print("[ERROR] Could not connect to webcam.")
        return
        
    # Attempt to set webcam to a standard resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    add_alert("System Initialized.")
    print("\n[INFO] Press 'q' to quit the application.")
    print("[INFO] Press 'z' to clear the analytics state.")
    
    while True:
        start_time = time.time()
        
        success, frame = cap.read()
        if not success:
            break
            
        annotated_frame = frame.copy()
        
        # Run YOLOv8 inference with multi-object tracking
        # persist=True enables the tracker, classes=[0] filters for 'person' class only
        results = model.track(frame, persist=True, classes=[0], verbose=False)
        
        # Draw the virtual polygon zone
        # Give it a translucent overlay for visual flair
        overlay = annotated_frame.copy()
        cv2.fillPoly(overlay, [ZONE_POLYGON], (255, 191, 0)) # Cyan-ish transparent zone
        cv2.addWeighted(overlay, 0.2, annotated_frame, 0.8, 0, annotated_frame)
        cv2.polylines(annotated_frame, [ZONE_POLYGON], isClosed=True, color=(255, 191, 0), thickness=2)
        cv2.putText(annotated_frame, "Perimeter ROI", (ZONE_POLYGON[0][0], ZONE_POLYGON[0][1] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 191, 0), 2)
                    
        current_inside = 0
        active_track_ids = set()
        
        # Process detection and tracking results
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().numpy()
            
            for box, track_id in zip(boxes, track_ids):
                active_track_ids.add(track_id)
                x1, y1, x2, y2 = map(int, box)
                
                # Calculate the centroid (bottom center where feet usually are works best for ground zones, 
                # but we'll use true center for webcam test)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                # Check if centroid is inside the defined polygon zone using OpenCV
                # >= 0 means inside or on the edge
                is_inside = cv2.pointPolygonTest(ZONE_POLYGON, (cx, cy), measureDist=False) >= 0
                
                # Initialize state for new tracks
                if track_id not in tracked_objects:
                    tracked_objects[track_id] = {
                        'in_zone': False,
                        'in_time': None,
                        'dwelled': False
                    }
                    
                obj = tracked_objects[track_id]
                
                # Analytics Logic
                if is_inside:
                    current_inside += 1
                    color = (0, 0, 255) # Red bounding box when inside
                    
                    if not obj['in_zone']:
                        # Edge case: Enter event fired
                        obj['in_zone'] = True
                        obj['in_time'] = time.time()
                        total_in += 1
                        add_alert(f"ID {track_id} Entered Zone")
                    else:
                        # Dwell/Loitering logic
                        dwell_time = time.time() - obj['in_time']
                        if dwell_time > LOITERING_THRESHOLD and not obj['dwelled']:
                            obj['dwelled'] = True
                            add_alert(f"Loitering! ID {track_id} > {LOITERING_THRESHOLD}s")
                else:
                    color = (0, 255, 0) # Green bounding box when outside
                    
                    if obj['in_zone']:
                        # Edge case: Exit event fired
                        obj['in_zone'] = False
                        total_out += 1
                        obj['dwelled'] = False # Reset dwell status
                        add_alert(f"ID {track_id} Left Zone")
                
                # Draw the bounding box and tracking visualization
                # Box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                
                # Centroid dot
                cv2.circle(annotated_frame, (cx, cy), 5, color, -1)
                
                # Track ID tag
                label = f"ID: {track_id}"
                (w_label, h_label), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated_frame, (x1, y1 - 20), (x1 + w_label, y1), color, -1)
                cv2.putText(annotated_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0) if is_inside else (255, 255, 255), 1)
                
                # Show dwell time if inside
                if obj['in_zone']:
                    dwell_time = time.time() - obj['in_time']
                    cv2.putText(annotated_frame, f"{dwell_time:.1f}s", (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Check crowd density alert
        if current_inside >= CROWD_DENSITY_LIMIT:
            cv2.putText(annotated_frame, "WARNING: CROWD DENSITY LIMIT REACHED", (20, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Simple debounce so we don't spam the log every frame
            if not any("Crowd" in msg for msg in list(alerts_log)[-1:] if len(alerts_log) > 0):
                add_alert("Crowd capacity breached.")
                
        # Clean up stale tracks to avoid memory leaks
        stale_tracks = [tid for tid in tracked_objects.keys() if tid not in active_track_ids and not tracked_objects[tid]['in_zone']]
        for tid in stale_tracks:
            del tracked_objects[tid]

        # Calculate performance metrics
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000
        fps = 1000 / latency_ms if latency_ms > 0 else 0
        
        # Create and attach the dashboard
        panel = draw_dashboard(annotated_frame, fps, latency_ms)
        combined_frame = np.hstack((annotated_frame, panel))
        
        # Display the result
        cv2.imshow("VCA DLOT - Edge Inference Prototype", combined_frame)
        
        # Handle keypresses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('z'):
            # Reset counters
            total_in = 0
            total_out = 0
            alerts_log.clear()
            add_alert("Counters Reset.")
            
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Application closed.")

if __name__ == "__main__":
    main()
