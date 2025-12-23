import argparse
import os
import time
import torch, cv2, numpy as np
from collections import deque
from torchvision import transforms
try:
    from scripts.train_voilencenet import ViolenceNet
except ModuleNotFoundError:
    from train_voilencenet import ViolenceNet

PRESETS = {
    'hits': {'threshold': 0.25, 'min_area': 800, 'motion_threshold': 30},
    'balanced': {'threshold': 0.30, 'min_area': 800, 'motion_threshold': 30},
    'strict': {'threshold': 0.35, 'min_area': 800, 'motion_threshold': 30}
}

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ViolenceNet().to(device)
model.load_state_dict(torch.load("models/violencenet.pth", map_location=device))
model.eval()

transform = transforms.Normalize([0.5] * 3, [0.5] * 3)
frames = deque(maxlen=16)

MIN_MODEL_CONF = 0.40        
SMOOTHING_ALPHA = 0.4        
smoothed_pred = 0.0

MOTION_HISTORY_SIZE = 8
IMPACT_THRESHOLD = 3.0     
VELOCITY_THRESHOLD = 2.0     

motion_history = deque(maxlen=MOTION_HISTORY_SIZE)
prev_flow_vectors = deque(maxlen=4)   
prev_velocities = deque(maxlen=4)     

impact_cooldown = 0.75       
last_impact_time = 0.0

last_detection_time = 0.0
DETECTION_COOLDOWN = 2.0  

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--threshold", type=float, default=0.35, help="Model confidence threshold")
    p.add_argument("--cam", default=0, help="Camera index (int) or device path (e.g. /dev/video1) for cv2.VideoCapture")
    p.add_argument("--min-area", type=int, default=500, help="Min contour area to draw box")
    p.add_argument("--motion-threshold", type=int, default=25, help="Threshold for motion binary map")
    p.add_argument("--save-dir", type=str, default="detections", help="Directory to save violent snapshots")
    p.add_argument("--preset", choices=['hits', 'balanced', 'strict'], help="Use preset configuration (hits: most sensitive, balanced: default, strict: fewer false alarms)")
    args = p.parse_args()
    
    
    if args.preset:
        if args.preset == 'hits':
            args.threshold = 0.25
            args.min_area = 800
            args.motion_threshold = 30
        elif args.preset == 'strict':
            args.threshold = 0.30
            args.min_area = 800
            args.motion_threshold = 30
    
    return args


args = parse_args()
MIN_MODEL_CONF = args.threshold  
min_area = args.min_area
motion_threshold = args.motion_threshold

os.makedirs(args.save_dir, exist_ok=True)

cam_arg = args.cam
try:
    cam_index = int(cam_arg)
    cap = cv2.VideoCapture(cam_index)
except Exception:
    cap = cv2.VideoCapture(str(cam_arg))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if args.preset:
    print(f"Camera started with {args.preset} preset:")
    if args.preset == 'hits':
        print("   Optimized for detecting hitting actions (most sensitive)")
    elif args.preset == 'balanced':
        print("   Using balanced detection settings")
    elif args.preset == 'strict':
        print("   Using strict settings (fewer false alarms)")
else:
    print(f"Camera started with custom settings:")
print(f"   Threshold: {args.threshold:.2f}, Min Area: {args.min_area}")
print("Press 'q' to quit")

prev_gray = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224))
    frames.append(rgb)

    if prev_gray is not None:
        diff = cv2.absdiff(prev_gray, gray)
        blur = cv2.GaussianBlur(diff, (5, 5), 0)
        _, thresh = cv2.threshold(blur, motion_threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    else:
        contours = []

    prev_gray = gray.copy()

    if prev_gray is not None:
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        fx, fy = flow[..., 0], flow[..., 1]
        current_vel = np.sqrt(fx*fx + fy*fy)
        prev_flow_vectors.append((fx, fy))
        mean_vel = np.mean(current_vel)
        prev_velocities.append(mean_vel)
        current_vel = None

    if len(frames) == 16:
        clip = torch.tensor(np.stack(frames)).permute(0, 3, 1, 2) / 255.0
        clip = torch.stack([transform(f) for f in clip])

        with torch.no_grad():
            pred = model(clip.unsqueeze(0).to(device)).item()

        smoothed_pred = SMOOTHING_ALPHA * pred + (1 - SMOOTHING_ALPHA) * smoothed_pred

        fh, fw = frame.shape[0], frame.shape[1]
        frame_area = fh * fw
        motion_area = 0.0
        if len(contours) > 0:
            motion_area = sum([cv2.contourArea(c) for c in contours])
        norm_motion = motion_area / (frame_area + 1e-6)
        motion_history.append(norm_motion)
        motion_mean = float(np.mean(motion_history)) if len(motion_history) > 0 else 0.0
        motion_diff = norm_motion - motion_mean

        all_indicators = (smoothed_pred > MIN_MODEL_CONF and 
                         norm_motion > 0.03 and 
                         motion_diff > 0.02)
        
        text_color = (0, 0, 255) if all_indicators else (255, 255, 255)

        cv2.putText(frame, f"P:{smoothed_pred:.2f}", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        cv2.putText(frame, f"M:{norm_motion:.3f}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        cv2.putText(frame, f"d:{motion_diff:.3f}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)

        has_impact = False
        has_model_confidence = smoothed_pred > MIN_MODEL_CONF
        
        if len(prev_flow_vectors) > 2 and len(prev_velocities) > 2:

            current_mean_vel = prev_velocities[-1]
            prev_mean_vel = prev_velocities[-2]
            

            fx, fy = prev_flow_vectors[-1]
            prev_fx, prev_fy = prev_flow_vectors[-2]
            
   
            acc_x = fx - prev_fx
            acc_y = fy - prev_fy
            acceleration = np.sqrt(acc_x**2 + acc_y**2)
            
            if current_mean_vel > VELOCITY_THRESHOLD:
                decel_mask = (acceleration > IMPACT_THRESHOLD) & (current_vel < prev_mean_vel * 0.5)
                impact_area = np.count_nonzero(decel_mask) / decel_mask.size
                
                if 0.01 < impact_area < 0.15:
                    now = time.time()
                    if now - last_impact_time > impact_cooldown:
                        has_impact = True
                        last_impact_time = now
        
        is_violent = has_model_confidence and has_impact

        all_thresholds_exceeded = (smoothed_pred > MIN_MODEL_CONF and 
                                 norm_motion > 0.03 and 
                                 motion_diff > 0.02)

        if all_thresholds_exceeded and is_violent:
            if prev_gray is not None and len(contours) > 0:
                sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
                
                for contour in sorted_contours:
                    if cv2.contourArea(contour) > min_area:
                        x, y, w, h = cv2.boundingRect(contour)
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

            now = time.time()
            if now - last_detection_time > DETECTION_COOLDOWN:
                last_detection_time = now
                try:
                    print("\a", end="", flush=True)
                except Exception:
                    pass
                ts = int(now)
                out_path = os.path.join(args.save_dir, f"det_{ts}.jpg")
                cv2.imwrite(out_path, frame)

    cv2.imshow("ViolenceNet Real-Time", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
