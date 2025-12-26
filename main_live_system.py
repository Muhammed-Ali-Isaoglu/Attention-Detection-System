import cv2 as cv 
import time
import torch
from ultralytics import YOLO
from torchvision import transforms
import sys
import numpy as np
from collections import deque
from PIL import Image
from model_architectures import GazeModel, HeadPoseModel


#  MODEL LOADING 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load YOLO model for face and eye detection
yolo_model = YOLO("./Models_weights/best.pt")  # Your trained face+eye model

# Load Eye Gaze Model
gaze_model = GazeModel(head_pose_dim=3, gaze_dim=2)
gaze_weights = torch.load("./Models_weights/best_gaze_model.pth", map_location=device)
gaze_model.load_state_dict(gaze_weights)
gaze_model.to(device)
gaze_model.eval()
print(" Gaze model loaded")

# Load Head Pose Model
head_pose_model = HeadPoseModel(feat_dim=128, output_head_dim=3)
head_pose_weights = torch.load("./Models_weights/best_head_pose_model.pth", map_location=device)
head_pose_model.load_state_dict(head_pose_weights)
head_pose_model.to(device)
head_pose_model.eval()
print(" Head pose model loaded")

#  NORMALIZATION TRANSFORMS
# Eye Gaze and Head Pose normalization (GRAYSCALE - as trained)
gaze_head_transform = transforms.Compose([
    transforms.Resize((36, 60)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# TEMPORAL SMOOTHING
class TemporalSmoother:
    """Apply moving average to attention scores"""
    def __init__(self, window_size=30):
        self.window_size = window_size
        self. scores = deque(maxlen=window_size)
    
    def smooth(self, score):
        """Add score and return smoothed average"""
        self.scores.append(score)
        return np.mean(list(self.scores))
    
    def reset(self):
        """Reset the smoother"""
        self.scores. clear()

# Initialize temporal smoothers
eye_smoother = TemporalSmoother(window_size=10)
head_smoother = TemporalSmoother(window_size=10)
final_smoother = TemporalSmoother(window_size=15)

#  HELPER FUNCTIONS 

def remove_duplicate_eyes(eyes, min_distance=30):
    if len(eyes) <= 1:
        return eyes
    
    filtered = []
    for eye in eyes:
        is_duplicate = False
        for existing in filtered: 
            dist = abs(eye['center_x'] - existing['center_x'])
            if dist < min_distance:
                # Keep the one with higher confidence
                if eye['conf'] > existing['conf']:
                    filtered.remove(existing)
                else:
                    is_duplicate = True
                break
        if not is_duplicate: 
            filtered.append(eye)
    
    return filtered


def validate_eye_crop(eye_crop):
    if eye_crop is None or eye_crop.size == 0:
        return False
    
    h, w = eye_crop.shape[:2]
    
    # Check minimum size
    if h < 10 or w < 10:
        return False
    
    # Check if too dark or too bright (likely bad detection)
    gray = cv.cvtColor(eye_crop, cv.COLOR_BGR2GRAY) if len(eye_crop.shape) == 3 else eye_crop
    mean_intensity = np.mean(gray)
    
    if mean_intensity < 20 or mean_intensity > 235:
        return False
    
    return True


# MODEL INFERENCE 


def get_eye_gaze_score(eye_crop_pil, head_pose_tensor):

    try:
        img_tensor = gaze_head_transform(eye_crop_pil)
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        with torch.inference_mode():
            gaze_output = gaze_model(img_tensor, head_pose_tensor)
        
        yaw_rad, pitch_rad = gaze_output[0].cpu().numpy()
        yaw_deg = abs(yaw_rad * 57.3)
        pitch_deg = abs(pitch_rad * 57.3)
        
        yaw_penalty = np.exp(-yaw_deg / 12.0)
        
        pitch_penalty = np.exp(-pitch_deg / 8.0) 
        
        # Weighted combination (pitch more important)
        score = 0.4 * yaw_penalty + 0.6 * pitch_penalty
        
        #  Extra penalty for looking UP specifically
        if pitch_rad > 0.1:
            score *= 0.85  
        
        #   Extreme angle penalty
        total_deviation = np.sqrt(yaw_deg**2 + pitch_deg**2)
        if total_deviation > 25:
            score *= 0.6
        
        return float(np. clip(score, 0, 1))
    
    except Exception as e:
        print(f" Eye gaze error: {e}")
        return 0.3

def get_head_pose_score(eye_crop_pil):
    try: 
        img_tensor = gaze_head_transform(eye_crop_pil)
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        with torch. no_grad():
            head_output = head_pose_model(img_tensor)
        
        yaw_rad, pitch_rad, roll_rad = head_output[0].cpu().numpy()
        yaw_deg = abs(yaw_rad * 57.3)
        pitch_deg = abs(pitch_rad * 57.3)
        roll_deg = abs(roll_rad * 57.3)
        
        #  Exponential decay instead of linear
        yaw_score = np.exp(-yaw_deg / 8.0)    
        pitch_score = np.exp(-pitch_deg / 6.0)
        roll_score = np.exp(-roll_deg / 15.0) 
        
        # Weighted average with roll
        head_score = 0.5 * yaw_score + 0.35 * pitch_score + 0.15 * roll_score
        
        if yaw_deg > 25 or pitch_deg > 20:   
            head_score *= 0.6  
        
        
        if yaw_deg > 15 or pitch_deg > 12: 
            head_score *= 0.85
        
        return float(np.clip(head_score, 0, 1)), head_output
    
    except Exception as e:  
        print(f" Head pose error: {e}")
        return 0.3, torch.zeros(1, 3, device=device)


    
def calculate_attention_score(eye_score, head_score):
    attention_score = 0.6 * eye_score + 0.4 * head_score
    return attention_score

def get_attention_label(attention_score):
    if attention_score >= 0.75:  #  Raised from 0.85 (too high)
        return " Highly Attentive", attention_score, (0, 255, 0)
    elif attention_score >= 0.63:  # Raised from 0.70
        return " Attentive", attention_score, (100, 255, 0)
    elif attention_score >= 0.50:  #  Lowered from 0.55
        return " Moderately Attentive", attention_score, (255, 200, 0)
    elif attention_score >= 0.35:  # Lowered from 0.40
        return " Distracted", attention_score, (255, 100, 0)
    else:
        return " Not Attentive", attention_score, (0, 0, 255)

#  MAIN DETECTION PIPELINE 

def capture_and_detect():
    cap = cv.VideoCapture(0)
    time.sleep(2)  # Give camera time to initialize
    
    if not cap.isOpened():
        print("Could not open camera")
        return False
    
    ret, frame = cap.read()
    
    if not ret:
        print("Could not read frame from camera")
        cap.release()
        return False
    
    print("Frame captured successfully")
    
    # Run YOLO detection
    results = yolo_model(frame, conf=0.4)
    
    # Create visualization frame
    vis_frame = frame.copy()
    
    # COLLECT DETECTIONS 
    face_boxes = []
    eye_boxes = []
    
    for result in results:
        boxes = result.boxes
        
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            
            if cls_id == 0:  # Human face
                face_boxes.append({
                    'bbox': (x1, y1, x2, y2),
                    'conf': conf
                })
            elif cls_id == 1:  # Human eye
                eye_boxes.append({
                    'bbox': (x1, y1, x2, y2),
                    'conf': conf,
                    'center_x':  (x1 + x2) / 2,
                    'center_y': (y1 + y2) / 2
                })
    
    print(f"\n Detections:  {len(face_boxes)} faces, {len(eye_boxes)} eyes")
    
    # PROCESS EACH FACE
    for face_idx, face_data in enumerate(face_boxes):
        face_x1, face_y1, face_x2, face_y2 = face_data['bbox']
        face_conf = face_data['conf']
        face_center_x = (face_x1 + face_x2) / 2
        
        print(f"Processing Face #{face_idx + 1} (confidence: {face_conf:.2f})")
        
        # Find eyes within this face region
        face_eyes = []
        for eye_data in eye_boxes:
            eye_x1, eye_y1, eye_x2, eye_y2 = eye_data['bbox']
            eye_cx = eye_data['center_x']
            eye_cy = eye_data['center_y']
            
            # Check if eye center is inside face bbox
            if (face_x1 < eye_cx < face_x2 and face_y1 < eye_cy < face_y2):
                face_eyes.append(eye_data)
        
        if len(face_eyes) == 0:
            print(" No eyes detected in face, skipping")
            # Draw face box in gray (skipped)
            cv.rectangle(vis_frame, (face_x1, face_y1), (face_x2, face_y2), (128, 128, 128), 2)
            cv.putText(vis_frame, "No Eyes", (face_x1, face_y1 - 10), 
                      cv. FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
            continue
        
        # Remove duplicate eye detections
        face_eyes = remove_duplicate_eyes(face_eyes, min_distance=30)
        
        # Sort eyes by x-coordinate (left to right)
        face_eyes = sorted(face_eyes, key=lambda e: e['center_x'])
        
        print(f"Found {len(face_eyes)} valid eye(s)")
        
        # PROCESS EYES
        eye_scores = []
        head_scores = []
        head_pose_tensors = []
        
        # Process up to 2 eyes (left and right)
        eyes_to_process = face_eyes[:2] if len(face_eyes) >= 2 else face_eyes
        
        for eye_idx, eye_data in enumerate(eyes_to_process):
            eye_x1, eye_y1, eye_x2, eye_y2 = eye_data['bbox']
            eye_conf = eye_data['conf']
            
            # Determine if left or right eye
            eye_side = "L" if eye_data['center_x'] < face_center_x else "R"
            
            # Crop eye region
            eye_crop_bgr = frame[eye_y1:eye_y2, eye_x1:eye_x2]
            
            # Validate crop
            if not validate_eye_crop(eye_crop_bgr):
                print(f" Eye {eye_side} crop invalid, skipping")
                continue
            
            # Convert to PIL Image
            eye_crop_rgb = cv.cvtColor(eye_crop_bgr, cv. COLOR_BGR2RGB)
            eye_crop_pil = Image.fromarray(eye_crop_rgb)
            
            # Run models
            head_score, head_pose_tensor = get_head_pose_score(eye_crop_pil)
            eye_score = get_eye_gaze_score(eye_crop_pil, head_pose_tensor)
            
            # Store results
            eye_scores.append(eye_score)
            head_scores.append(head_score)
            head_pose_tensors.append(head_pose_tensor)
            
            # Draw eye bounding box
            cv.rectangle(vis_frame, (eye_x1, eye_y1), (eye_x2, eye_y2), (255, 255, 0), 2)
            cv.putText(vis_frame, eye_side, (eye_x1, eye_y1 - 5), 
                      cv. FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            
            print(f"Eye {eye_side}:  gaze={eye_score:.3f}, head={head_score:.3f}, conf={eye_conf:.2f}")
        
        # Check if we got any valid predictions
        if len(eye_scores) == 0:
            print(" No valid eye predictions, skipping face")
            continue
        
        # AVERAGE PREDICTIONS
        final_eye_score = np.mean(eye_scores)
        final_head_score = np.mean(head_scores)
        
        # Apply temporal smoothing
        final_eye_score_smooth = eye_smoother.smooth(final_eye_score)
        final_head_score_smooth = head_smoother.smooth(final_head_score)
        
        # Calculate fused attention score
        attention_score = calculate_attention_score(final_eye_score_smooth, final_head_score_smooth)
        
        # Apply final temporal smoothing
        attention_score_smooth = final_smoother.smooth(attention_score)
        
        # Get attention label
        label, score,box_color = get_attention_label(attention_score_smooth)
        
        # VISUALIZATION
        # Draw face bounding box
        cv.rectangle(vis_frame, (face_x1, face_y1), (face_x2, face_y2), box_color, 2)
        
        # Draw label
        label_text = f"{label} ({score:.2f})"
        cv.putText(vis_frame, label_text, (face_x1, face_y1 - 10), 
                  cv.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
        
        # Draw detailed scores
        detail_y = face_y2 + 20
        cv.putText(vis_frame, f"Eye:  {final_eye_score_smooth:.2f}", 
                  (face_x1, detail_y), cv.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        cv.putText(vis_frame, f"Head: {final_head_score_smooth:.2f}", 
                  (face_x1, detail_y + 20), cv.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv.putText(vis_frame, f"Eyes used: {len(eye_scores)}", 
                  (face_x1, detail_y + 40), cv.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        #  CONSOLE OUTPUT
        print(f"\n{'='*70}")
        print(f" Final Result For Face #{face_idx + 1}")
        print(f"Eyes used:            {len(eye_scores)}")
        print(f"eye score:       {final_eye_score:.3f}")
        print(f"head score:      {final_head_score:.3f}")
        print(f"Final attention:      {attention_score_smooth:.3f}")
        print(f"Status:              {label}")
    
    # DISPLAY RESULT
    cv.imshow("Attention Detection System", vis_frame)
    print("\n Press any key to close the window")
    
    while True:
        key = cv.waitKey(30)
        if key != -1:
            break
        if cv.getWindowProperty("Attention Detection System", cv.WND_PROP_VISIBLE) < 1:
            break
    
    cv.destroyAllWindows()
    cap.release()
    return True


# MAIN ENTRY POINT

if __name__ == "__main__":
    try:
        print(" ATTENTION DETECTION SYSTEM")
        print(f"Device: {device}")
        print(f"YOLO Model:  Loaded")
        print(f"Gaze Model: Loaded")
        print(f"Head Pose Model: Loaded")
        
        capture_and_detect()
        
        print("\n System terminated successfully")
        
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n Error:  {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)