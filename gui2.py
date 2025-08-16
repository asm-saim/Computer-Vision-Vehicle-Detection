import cv2
import numpy as np
from ultralytics import YOLO
import sys

SLOWDOWN_MS = 50  # Display delay (50ms = 20 FPS display)
SLOWDOWN_FACTOR = 0.5  # Output video speed: 0.5 = half speed, 2.0 = double speed

# Path to your video file
VIDEO_PATH = 'vehicles.mp4'  # Change if needed
MODEL_PATH = 'yolov8n.pt'   # Change if needed

# Annotation coordinates from 1366x768 image
ANNOT_LINE_IN_START = (6, 570)
ANNOT_LINE_IN_END   = (358, 641)

ANNOT_LINE_OUT_START = (557, 466)
ANNOT_LINE_OUT_END   = (787, 474)

ANNOT_W, ANNOT_H = (1366,768) 

# Vehicle class IDs in COCO dataset
VEHICLE_CLASS_IDS = [2, 3, 5, 7]  # car, motorcycle, bus, truck

def main():
    try:
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"\n[ERROR] Failed to load YOLO model from '{MODEL_PATH}'.")
        print("Make sure you are using the official yolov8n.pt from Ultralytics releases.")
        print("If you are using PyTorch >=2.6, try downgrading to <2.6 or updating Ultralytics.")
        print("Error details:", e)
        sys.exit(1)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print('Failed to open video file.')
        return

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
    # Calculate output FPS for slower video
    output_fps = fps * SLOWDOWN_FACTOR  # Reduce FPS to slow down video
    
    print(f"[INFO] Source FPS: {fps}")
    print(f"[INFO] Output FPS: {output_fps} (slowdown factor: {SLOWDOWN_FACTOR})")
    print(f"[INFO] Total frames: {total_frames}")
    print(f"[INFO] Original duration: {duration:.2f} seconds")
    print(f"[INFO] Output duration: {duration / SLOWDOWN_FACTOR:.2f} seconds")

    # Read first frame to get original size
    ret, frame = cap.read()
    if not ret:
        print('Failed to read first frame.')
        return
    orig_h, orig_w = frame.shape[:2]
    print(f"[INFO] Frame size: {orig_w}x{orig_h}")

    # Create VideoWriter with slower FPS
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output_video.mp4', fourcc, output_fps, (orig_w, orig_h))
    
    # Check if VideoWriter was initialized properly
    if not out.isOpened():
        print("[ERROR] Failed to initialize VideoWriter")
        return

    # Scale annotation coordinates to original frame size
    def scale_point(pt):
        x, y = pt
        return (int(x * orig_w / ANNOT_W), int(y * orig_h / ANNOT_H))
    
    LINE_IN_START = scale_point(ANNOT_LINE_IN_START)
    LINE_IN_END = scale_point(ANNOT_LINE_IN_END)
    LINE_OUT_START = scale_point(ANNOT_LINE_OUT_START)
    LINE_OUT_END = scale_point(ANNOT_LINE_OUT_END)

    # Rewind video to first frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    in_count = 0
    out_count = 0
    already_counted_in = set()
    already_counted_out = set()
    track_history = {}
    
    frame_count = 0
    processed_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"[INFO] Finished processing. Read {frame_count} frames, processed {processed_frames}")
            break
            
        frame_count += 1
        
        # Use YOLOv8's built-in tracking
        results = model.track(frame, persist=True, tracker="botsort.yaml", verbose=False)[0]
        boxes = results.boxes
        
        # Process frame even if no detections (to maintain video continuity)
        if boxes is None or boxes.xyxy is None:
            # Still draw the lines on empty frames
            cv2.line(frame, LINE_IN_START, LINE_IN_END, (255, 0, 0), 2)
            cv2.line(frame, LINE_OUT_START, LINE_OUT_END, (0, 0, 255), 2)
            
            # Draw counts
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 3.5
            thickness = 12
            padding_top = 20
            padding_left = 20
            (text_width, text_height), _ = cv2.getTextSize(f'In: {in_count}', font, font_scale, thickness)
            x_in = padding_left
            y_in = padding_top + text_height
            x_out = padding_left
            y_out = y_in + text_height + 20
            cv2.putText(frame, f'In: {in_count}', (x_in, y_in), font, font_scale, (0,255,0), thickness)
            cv2.putText(frame, f'Out: {out_count}', (x_out, y_out), font, font_scale, (0,0,255), thickness)
        else:
            class_ids = boxes.cls.cpu().numpy().astype(int)
            xyxy = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None]*len(xyxy)
            vehicle_indices = [i for i, cid in enumerate(class_ids) if cid in VEHICLE_CLASS_IDS]

            # Draw lines
            cv2.line(frame, LINE_IN_START, LINE_IN_END, (255, 0, 0), 2)
            cv2.line(frame, LINE_OUT_START, LINE_OUT_END, (0, 0, 255), 2)
            
            # Function to check which side of a line a point is on
            def point_side(line_start, line_end, point):
                return np.sign((line_end[0] - line_start[0]) * (point[1] - line_start[1]) -
                            (line_end[1] - line_start[1]) * (point[0] - line_start[0]))

            # Draw and count
            for idx in vehicle_indices:
                x1, y1, x2, y2 = map(int, xyxy[idx])
                track_id = track_ids[idx]
                center = ((x1 + x2) // 2, (y1 + y2) // 2)

                # Track history for direction
                if track_id not in track_history:
                    track_history[track_id] = []

                track_history[track_id].append(center)
                if len(track_history[track_id]) > 10:  # keep a short history
                    track_history[track_id].pop(0)

                # Check IN line crossing
                if len(track_history[track_id]) >= 2:
                    side_prev = point_side(LINE_IN_START, LINE_IN_END, track_history[track_id][0])
                    side_curr = point_side(LINE_IN_START, LINE_IN_END, track_history[track_id][-1])
                    if side_prev < 0 and side_curr > 0 and track_id not in already_counted_in:
                        in_count += 1
                        already_counted_in.add(track_id)

                # Check OUT line crossing
                if len(track_history[track_id]) >= 2:
                    side_prev = point_side(LINE_OUT_START, LINE_OUT_END, track_history[track_id][0])
                    side_curr = point_side(LINE_OUT_START, LINE_OUT_END, track_history[track_id][-1])
                    if side_prev > 0 and side_curr < 0 and track_id not in already_counted_out:
                        out_count += 1
                        already_counted_out.add(track_id)

                # Draw bbox and center
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.circle(frame, center, 5, (0, 255, 0), -1)
                cv2.putText(frame, f'ID {track_id}', (center[0]-10, center[1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

            # Draw counts
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 3.5
            thickness = 12
            padding_top = 20
            padding_bottom = 20
            padding_left = 20
            padding_right = 20

            (text_width, text_height), _ = cv2.getTextSize(f'In: {in_count}', font, font_scale, thickness)
            x_in = padding_left
            y_in = padding_top + text_height
            x_out = padding_left
            y_out = y_in + text_height + 20

            cv2.putText(frame, f'In: {in_count}', (x_in, y_in), font, font_scale, (0,255,0), thickness)
            cv2.putText(frame, f'Out: {out_count}', (x_out, y_out), font, font_scale, (0,0,255), thickness)

        # Write frame to output video (CRITICAL: This should happen for every frame)
        out.write(frame)
        processed_frames += 1
        
        # Display progress
        if frame_count % 30 == 0:  # Print every 30 frames
            progress = (frame_count / total_frames) * 100
            print(f"[INFO] Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)")

        # Display frame matching the slowdown
        display_frame = cv2.resize(frame, (960, 540))
        cv2.imshow('Vehicle Counting', display_frame)
        
        key = cv2.waitKey(SLOWDOWN_MS) & 0xFF
        if key == ord('q'):
            print(f"[INFO] User quit at frame {frame_count}")
            break

    # Cleanup
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print(f"[INFO] Processing complete!")
    print(f"[INFO] Input video: {total_frames} frames ({duration:.2f}s)")
    print(f"[INFO] Output video: {processed_frames} frames")
    print(f"[INFO] Output saved as: output_video.mp4")

if __name__ == '__main__':
    main()