"""
Edge AI Video Content Analysis (VCA) Demo
==========================================
Replicates core VCA DLOT pipeline:
  - Real-time object detection (YOLOv8n, CPU-only)
  - Multi-object tracking with persistent IDs
  - Speed Estimation (m/s physics calculation)
  - Interactive polygon zone management (live drawing)
  - Entry/exit counting + direction logic
  - Dwell time & loitering alerts
  - Live Heatmap Generation for motion tracking
  - Live FPS + latency dashboard

Install: pip install ultralytics opencv-python numpy
Run:     python demo2.py [optional_video.mp4]
"""

import cv2
import numpy as np
import time
from collections import defaultdict, deque
from ultralytics import YOLO
import sys

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
CONF_THRESHOLD      = 0.4       # detection confidence
CLASSES_TO_DETECT   = [0]       # 0=person, 2=car, 24=bag
LOITER_SECONDS      = 4         # seconds before loitering alert
CROWD_THRESHOLD     = 3         # people in zone before crowd alert
MAX_ALERTS          = 6         # max alerts shown in dashboard
IOU_THRESHOLD       = 0.3       # tracker IoU match threshold
MAX_DISAPPEARED     = 20        # frames before track is dropped
TRACK_HISTORY       = 30        # frames of centroid history kept

# Speed Physics
HUMAN_HEIGHT_M      = 1.7       # Assumed human height for pixel-to-meter calibration
SPEED_ALERT_THRESH  = 2.2       # m/s threshold for "running/fast" alert

# Colors (BGR)
COLOR_ZONE_NORMAL   = (0, 255, 100)
COLOR_ZONE_ALERT    = (0, 0, 255)
COLOR_BOX           = (255, 200, 0)
COLOR_TRACK         = (0, 200, 255)
COLOR_DASHBOARD     = (15, 15, 15)
COLOR_ALERT_TEXT    = (0, 80, 255)
COLOR_GOOD_TEXT     = (0, 220, 80)
COLOR_WHITE         = (255, 255, 255)
COLOR_YELLOW        = (0, 220, 255)

# WINDOW CONFIG
WINDOW_NAME = "Edge VCA System - Proscend BTP Demo"

# ─────────────────────────────────────────────
# CENTROID TRACKER
# ─────────────────────────────────────────────
class CentroidTracker:
    def __init__(self, max_disappeared=MAX_DISAPPEARED, iou_thresh=IOU_THRESHOLD):
        self.next_id       = 0
        self.objects       = {}       # id -> centroid
        self.boxes         = {}       # id -> bbox
        self.disappeared   = defaultdict(int)
        self.max_dis       = max_disappeared
        self.iou_thresh    = iou_thresh

    def _iou(self, a, b):
        ax1,ay1,ax2,ay2 = a
        bx1,by1,bx2,by2 = b
        ix1,iy1 = max(ax1,bx1), max(ay1,by1)
        ix2,iy2 = min(ax2,bx2), min(ay2,by2)
        inter = max(0,ix2-ix1)*max(0,iy2-iy1)
        ua = (ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter
        return inter/ua if ua>0 else 0

    def update(self, detections):
        if not detections:
            for oid in list(self.disappeared):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_dis:
                    for d in [self.objects, self.boxes, self.disappeared]:
                        d.pop(oid, None)
            return dict(self.objects), dict(self.boxes)

        new_centroids = [((x1+x2)//2,(y1+y2)//2) for x1,y1,x2,y2 in detections]

        if not self.objects:
            for i, (c, b) in enumerate(zip(new_centroids, detections)):
                self.objects[self.next_id] = c
                self.boxes[self.next_id]   = b
                self.next_id += 1
            return dict(self.objects), dict(self.boxes)

        matched, unmatched_det = set(), set(range(len(detections)))
        for oid, old_box in list(self.boxes.items()):
            best_iou, best_idx = -1, -1
            for i, det in enumerate(detections):
                if i in matched: continue
                s = self._iou(old_box, det)
                if s > best_iou:
                    best_iou, best_idx = s, i
            if best_iou >= self.iou_thresh and best_idx >= 0:
                self.objects[oid]  = new_centroids[best_idx]
                self.boxes[oid]    = detections[best_idx]
                self.disappeared[oid] = 0
                matched.add(best_idx)
                unmatched_det.discard(best_idx)
            else:
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_dis:
                    for d in [self.objects, self.boxes, self.disappeared]:
                        d.pop(oid, None)

        for i in unmatched_det:
            self.objects[self.next_id] = new_centroids[i]
            self.boxes[self.next_id]   = detections[i]
            self.disappeared[self.next_id] = 0
            self.next_id += 1

        return dict(self.objects), dict(self.boxes)


# ─────────────────────────────────────────────
# ZONE MANAGER
# ─────────────────────────────────────────────
class Zone:
    def __init__(self, name, points, crowd_threshold=CROWD_THRESHOLD):
        self.name            = name
        self.points          = np.array(points, dtype=np.int32)
        self.crowd_thresh    = crowd_threshold
        self.inside_ids      = set()
        self.enter_count     = 0
        self.exit_count      = 0
        self.dwell_start     = {}   
        self.in_alert        = False

    def point_inside(self, pt):
        return cv2.pointPolygonTest(self.points, (float(pt[0]), float(pt[1])), False) >= 0

    def update(self, tracked_objects):
        current_inside = set()
        for oid, centroid in tracked_objects.items():
            if self.point_inside(centroid):
                current_inside.add(oid)
                if oid not in self.inside_ids:
                    self.enter_count += 1
                    self.dwell_start[oid] = time.time()
        for oid in self.inside_ids - current_inside:
            self.exit_count += 1
            self.dwell_start.pop(oid, None)
        self.inside_ids = current_inside
        self.in_alert = len(self.inside_ids) >= self.crowd_thresh

    def get_dwell(self, oid):
        if oid in self.dwell_start:
            return time.time() - self.dwell_start[oid]
        return 0

    def draw(self, frame):
        color = COLOR_ZONE_ALERT if self.in_alert else COLOR_ZONE_NORMAL
        overlay = frame.copy()
        cv2.fillPoly(overlay, [self.points], color)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.polylines(frame, [self.points], True, color, 2)
        cx = int(np.mean(self.points[:,0]))
        cy = int(np.mean(self.points[:,1]))
        cv2.putText(frame, self.name, (cx-20, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


# ─────────────────────────────────────────────
# ALERT LOG
# ─────────────────────────────────────────────
class AlertLog:
    def __init__(self, maxlen=MAX_ALERTS):
        self.alerts = deque(maxlen=maxlen)

    def add(self, msg):
        ts = time.strftime("%H:%M:%S")
        self.alerts.appendleft(f"[{ts}] {msg}")
        print(f"[{ts}] ALERT: {msg}")

    def get(self):
        return list(self.alerts)


# ─────────────────────────────────────────────
# INTERACTIVE ZONE DRAWER
# ─────────────────────────────────────────────
class ZoneDrawer:
    def __init__(self):
        self.points    = []
        self.all_zones = []
        self.zone_idx  = 0
        self.mouse_pos = None

    def callback(self, event, x, y, flags, param):
        self.mouse_pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.points:
                self.points.pop()

    def draw_preview(self, frame):
        for pt in self.points:
            cv2.circle(frame, pt, 5, (0, 255, 255), -1)
            
        if len(self.points) > 1:
            cv2.polylines(frame, [np.array(self.points)], False, (0, 255, 255), 2)
            
        if self.points and self.mouse_pos:
            cv2.line(frame, self.points[-1], self.mouse_pos, (200, 200, 200), 1, cv2.LINE_AA)
            if len(self.points) >= 2:
                cv2.line(frame, self.points[0], self.mouse_pos, (0, 100, 200), 1, cv2.LINE_AA)

    def save_current_zone(self):
        if len(self.points) >= 3:
            name = f"Zone {chr(65+self.zone_idx)}"
            self.all_zones.append(Zone(name, self.points.copy()))
            self.zone_idx += 1
            self.points = []
            return True
        return False


# ─────────────────────────────────────────────
# DASHBOARD DRAWING
# ─────────────────────────────────────────────
def draw_dashboard(frame, fps, latency_ms, zones, alerts, total_in, total_out, show_heatmap, active_speeds, loiter_count, active_people):
    h, w = frame.shape[:2]
    dw = 300 
    dash = np.full((h, dw, 3), COLOR_DASHBOARD, dtype=np.uint8)

    def txt(img, s, y, color=COLOR_WHITE, scale=0.52, thickness=1):
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)

    # Header
    cv2.rectangle(dash, (0,0), (dw,40), (30,30,30), -1)
    txt(dash, "EDGE VCA DASHBOARD", 26, COLOR_YELLOW, 0.55, 2)

    # Performance
    y = 65
    fps_color  = COLOR_GOOD_TEXT if fps > 10 else COLOR_ALERT_TEXT
    txt(dash, f"FPS:      {fps:.1f}", y, fps_color)
    txt(dash, f"Latency:  {latency_ms:.1f} ms", y+22)
    txt(dash, f"Device:   CPU (Edge Inference)", y+44, (180,180,180))
    txt(dash, f"Heatmap:  {'ON' if show_heatmap else 'OFF'} (Press H)", y+66, (0,255,255))
    cv2.line(dash, (10,y+85),(dw-10,y+85),(60,60,60),1)

    # Flow Analytics & Live Metrics
    y = 165
    txt(dash, "LIVE METRICS & SPEED", y, COLOR_YELLOW, 0.5)
    txt(dash, f"Active Tracking: {active_people}", y+22, COLOR_WHITE)
    
    avg_spd = float(np.mean(active_speeds)) if active_speeds else 0.0
    max_spd = float(np.max(active_speeds)) if active_speeds else 0.0
    txt(dash, f"Avg Speed    : {avg_spd:.2f} m/s", y+44, COLOR_WHITE)
    txt(dash, f"Max Speed    : {max_spd:.2f} m/s", y+66, COLOR_ALERT_TEXT if max_spd>SPEED_ALERT_THRESH else COLOR_WHITE)
    txt(dash, f"Loitering Now: {loiter_count}", y+88, COLOR_ALERT_TEXT if loiter_count>0 else COLOR_GOOD_TEXT)
    cv2.line(dash, (10,y+105),(dw-10,y+105),(60,60,60),1)

    # Flow Summary
    y = 285
    txt(dash, "FLOW SUMMARY", y, COLOR_YELLOW, 0.5)
    txt(dash, f"Total Entry : {total_in}", y+22, COLOR_GOOD_TEXT)
    txt(dash, f"Total Exit  : {total_out}", y+44, (100,100,255))
    cv2.line(dash, (10, y+65), (dw-10, y+65), (60,60,60), 1)

    # Zones
    y = 365
    txt(dash, "ZONE STATUS", y, COLOR_YELLOW, 0.5)
    
    display_zones = zones[:3]
    for i, z in enumerate(display_zones):
        col = COLOR_ALERT_TEXT if z.in_alert else COLOR_GOOD_TEXT
        status = "ALERT" if z.in_alert else "OK"
        txt(dash, f"{z.name}: {len(z.inside_ids)} p. [{status}]", y+22+i*22, col)
        
    if len(zones) > 3:
        txt(dash, f"... +{len(zones)-3} more zones", y+22+3*22, (150,150,150))
        y_offset = y + 22 + 4*22
    else:
        y_offset = y + 22 + len(display_zones)*22
        
    cv2.line(dash, (10, y_offset), (dw-10, y_offset), (60,60,60), 1)

    # Alert log
    y_offset += 20
    txt(dash, "ALERT LOG", y_offset, COLOR_YELLOW, 0.5)
    for a in alerts:
        y_offset += 22
        if y_offset > h-10: break
        txt(dash, a, y_offset, COLOR_ALERT_TEXT, 0.42)

    return np.hstack([frame, dash])


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*55)
    print("  EDGE AI VIDEO CONTENT ANALYSIS — DEMO")
    print("="*55)
    print("\nLoading YOLOv8n model...")

    model   = YOLO("yolov8n.pt")
    tracker = CentroidTracker()
    alert_log = AlertLog()

    track_history = defaultdict(lambda: deque(maxlen=TRACK_HISTORY))
    track_times   = defaultdict(lambda: deque(maxlen=TRACK_HISTORY))

    total_in   = 0
    total_out  = 0
    
    # State tracking sets for preventing alarm spam
    loitering_ids = set()
    loitering_alerted = set()
    speeding_alerted = set()

    video_source = sys.argv[1] if len(sys.argv) > 1 else 0
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        source_name = "webcam" if video_source == 0 else f"video file '{video_source}'"
        print(f"ERROR: Cannot open {source_name}.")
        return

    ret, frame = cap.read()
    if not ret:
        print("ERROR: Cannot read frame.")
        return

    h, w = frame.shape[:2]
    
    heatmap_acc = np.zeros((h, w), dtype=np.float32)
    show_heatmap = False

    cv2.namedWindow(WINDOW_NAME)
    
    # ── ZONE DRAWING PHASE ────────────────────────────────
    drawer = ZoneDrawer()
    cv2.setMouseCallback(WINDOW_NAME, drawer.callback)

    while True:
        ret, frame = cap.read()
        if not ret: break

        display = frame.copy()
        
        bg_dim = np.zeros_like(display)
        cv2.addWeighted(display, 0.6, bg_dim, 0.4, 0, display)

        for z in drawer.all_zones:
            z.draw(display)
            
        drawer.draw_preview(display)

        cv2.rectangle(display, (0, 0), (w, 95), (25, 25, 25), -1)
        cv2.putText(display, "STEP 1: ZONE SETUP", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display, "L-Click: Add points  |  R-Click: Undo last point", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(display, "ENTER: Save Zone   |  C: Clear current drawing", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.putText(display, f"Saved Zones: {len(drawer.all_zones)}", (w - 180, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.rectangle(display, (w - 190, 60), (w - 10, 90), (0, 100, 255), -1)
        cv2.putText(display, "Press 'D' to START", (w - 180, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        cv2.imshow(WINDOW_NAME, display)
        
        key = cv2.waitKey(30) & 0xFF
        if key == ord('d') or key == ord('D'):
            break
        elif key == 13 or key == ord(' '):  # Enter or Space
            success = drawer.save_current_zone()
            if not success:
                print("Need at least 3 points to save a zone!")
        elif key == ord('c') or key == ord('C'):
            drawer.points = []

    if not drawer.all_zones:
        margin = 0.25
        pts = [
            (int(w*margin), int(h*margin)),
            (int(w*(1-margin)), int(h*margin)),
            (int(w*(1-margin)), int(h*(1-margin))),
            (int(w*margin), int(h*(1-margin))),
        ]
        drawer.all_zones.append(Zone("Zone A", pts))
        print("No zones drawn — default central zone created.")

    zones = drawer.all_zones
    print(f"\n[{len(zones)} zone(s) active] Starting edge inference pipeline...\n")

    prev_inside = {z.name: set() for z in zones}
    fps_counter = deque(maxlen=30)
    
    cv2.setMouseCallback(WINDOW_NAME, lambda *args: None)

    # ── TRACKING PHASE ────────────────────────────────
    while True:
        t0 = time.time()

        ret, frame = cap.read()
        if not ret: break

        t_inf = time.time()
        results = model(frame, classes=CLASSES_TO_DETECT, conf=CONF_THRESHOLD, verbose=False)[0]
        latency_ms = (time.time() - t_inf) * 1000

        detections = []
        if results.boxes is not None and len(results.boxes):
            for box in results.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                detections.append((x1,y1,x2,y2))

        tracked_objects, tracked_boxes = tracker.update(detections)

        for oid, centroid in tracked_objects.items():
            cv2.circle(heatmap_acc, centroid, 25, 1.0, -1)

        for z in zones:
            old_inside = prev_inside[z.name].copy()
            z.update(tracked_objects)
            new_inside = z.inside_ids.copy()

            entered = new_inside - old_inside
            exited  = old_inside - new_inside
            total_in  += len(entered)
            total_out += len(exited)

            for oid in entered:
                alert_log.add(f"{z.name}: ID {oid} Entered")
            for oid in exited:
                alert_log.add(f"{z.name}: ID {oid} Exited")
                loitering_ids.discard(oid)
                loitering_alerted.discard(oid)
                speeding_alerted.discard(oid)

            if z.in_alert and not old_inside:  
                alert_log.add(f"{z.name}: CROWD LIMIT REACHED")

            for oid in new_inside:
                dwell = z.get_dwell(oid)
                if dwell > LOITER_SECONDS and oid not in loitering_alerted:
                    loitering_ids.add(oid)
                    loitering_alerted.add(oid)
                    alert_log.add(f"{z.name}: ID {oid} LOITERING > {LOITER_SECONDS}s")

            prev_inside[z.name] = new_inside

        display_frame = frame.copy()
        if show_heatmap:
            norm_heat = cv2.normalize(heatmap_acc, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            colored_heat = cv2.applyColorMap(norm_heat, cv2.COLORMAP_JET)
            mask = norm_heat > 5
            display_frame[mask] = cv2.addWeighted(display_frame, 0.4, colored_heat, 0.6, 0)[mask]
            cv2.putText(display_frame, "HEATMAP ACTIVE", (w - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        for z in zones:
            z.draw(display_frame)

        active_speeds = []
        active_people = len(tracked_objects)
        loiter_count  = len(loitering_ids)

        for oid, centroid in tracked_objects.items():
            box = tracked_boxes.get(oid)
            if box:
                x1,y1,x2,y2 = box
                
                # --- SPEED ESTIMATION PHYSICS ---
                track_history[oid].append(centroid)
                track_times[oid].append(time.time())
                
                speed_ms = 0.0
                if len(track_history[oid]) >= 5:
                    dx = track_history[oid][-1][0] - track_history[oid][0][0]
                    dy = track_history[oid][-1][1] - track_history[oid][0][1]
                    dist_px = np.hypot(dx, dy)
                    dt = track_times[oid][-1] - track_times[oid][0]
                    
                    if dt > 0.1:
                        # Dynamic Calibration: Assuming average human is 1.7m tall
                        bb_height = y2 - y1
                        ppm = bb_height / HUMAN_HEIGHT_M # pixels per meter
                        if ppm > 0:
                            speed_ms = (dist_px / dt) / ppm
                            
                if speed_ms > 0:
                    active_speeds.append(speed_ms)

                # --- VISUALS ---
                is_loitering = oid in loitering_ids
                is_speeding = speed_ms > SPEED_ALERT_THRESH
                
                if is_speeding:
                    box_color = (0, 0, 255) # Red for fast
                    if oid not in speeding_alerted:
                        speeding_alerted.add(oid)
                        alert_log.add(f"ALERT! ID {oid} Abnormal Speed: {speed_ms:.1f}m/s")
                elif is_loitering:
                    box_color = COLOR_ALERT_TEXT 
                else:
                    box_color = COLOR_BOX
                    
                cv2.rectangle(display_frame, (x1,y1), (x2,y2), box_color, 2)

                max_dwell = max((z.get_dwell(oid) for z in zones if oid in z.inside_ids), default=0)
                
                label = f"ID:{oid}"
                if max_dwell > 0:
                    label += f" {max_dwell:.1f}s"
                if speed_ms > 0.5: # Only show speed if moving meaningfully
                    label += f" {speed_ms:.1f}m/s"
                if is_loitering:
                    label += " LOITER"
                if is_speeding:
                    label += " FAST"

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(display_frame, (x1, y1-th-6), (x1+tw+4, y1), box_color, -1)
                cv2.putText(display_frame, label, (x1+2, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

            pts = list(track_history[oid])
            for i in range(1, len(pts)):
                alpha = int(255 * i / len(pts))
                cv2.line(display_frame, pts[i-1], pts[i], (0, alpha, 255), 2)

            cv2.circle(display_frame, centroid, 4, COLOR_TRACK, -1)

        t1 = time.time()
        fps_counter.append(1.0 / max(t1-t0, 1e-6))
        fps = np.mean(fps_counter)

        combined = draw_dashboard(display_frame, fps, latency_ms, zones, alert_log.get(), total_in, total_out, show_heatmap, active_speeds, loiter_count, active_people)

        cv2.imshow(WINDOW_NAME, combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('h') or key == ord('H'):
            show_heatmap = not show_heatmap

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()