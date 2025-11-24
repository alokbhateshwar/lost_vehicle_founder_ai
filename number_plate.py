import cv2
import os
import numpy as np
import time
import threading
from threading import Thread
import sys
import easyocr 
import pandas as pd 

# =================================================================
# --- CONFIGURATION (CRUCIAL) ---
# =================================================================

# --- FILE PATHS ---
STOLEN_LIST_PATH = r"D:\data science projects\ocr\stolen_vehicles.csv" 
HARCASCADE_PATH = "model/haarcascade_russian_plate_number.xml" 
PLATE_SAVE_DIR = "plates_for_ocr" 

# --- DETECTION THRESHOLDS ---
MIN_AREA = 500      # Minimum area to draw a box around a plate
TRIGGER_AREA = 1500 # Increase this value (e.g., from 1000 to 1500) to wait for a LARGER, more "proper" plate
COOLDOWN_TIME = 2   # Cooldown in seconds to prevent saving the same result repeatedly

# --- EASYOCR SETUP ---
try:
    reader = easyocr.Reader(['en'], gpu=False)
except Exception as e:
    print(f"FATAL ERROR: Could not initialize EasyOCR. Details: {e}")
    sys.exit(1)

# --- LOAD STOLEN VEHICLE LIST ---
try:
    stolen_df = pd.read_csv(STOLEN_LIST_PATH)
    PLATE_COLUMN_NAME = 'PlateNumber'
    if PLATE_COLUMN_NAME not in stolen_df.columns:
         raise KeyError(f"CSV missing required column: {PLATE_COLUMN_NAME}")
    
    stolen_df[PLATE_COLUMN_NAME] = stolen_df[PLATE_COLUMN_NAME].astype(str).str.replace(r'[^A-Z0-9]', '', regex=True).str.upper()
    print(f"INFO: Loaded {len(stolen_df)} records for stolen vehicle check.")
except Exception as e:
    print(f"FATAL ERROR: Failed to load or process CSV list from {STOLEN_LIST_PATH}. Details: {e}")
    stolen_df = None

# --- INITIAL SETUP ---
try:
    if not os.path.exists(PLATE_SAVE_DIR): os.makedirs(PLATE_SAVE_DIR)
    if not os.path.exists('plates'): os.makedirs('plates')
    plate_cascade = cv2.CascadeClassifier(HARCASCADE_PATH)
    if plate_cascade.empty(): raise IOError("Could not load Haar cascade file.")
except Exception as e:
    print(f"FATAL ERROR: Setup failed. Details: {e}"); sys.exit(1)

cap = cv2.VideoCapture(0)
if not cap.isOpened(): print("FATAL ERROR: Could not open video stream."); sys.exit(1)
cap.set(3, 640); cap.set(4, 480)

# =================================================================
# --- UTILITY CLASSES (Multi-Threading & Rate Counter) ---
# =================================================================

class RateCounter:
    """Class for finding the iterations/second of a process."""
    def __init__(self):
        self.start_time = None
        self.iterations = 0
    def start(self):
        self.start_time = time.perf_counter()
        return self
    def increment(self):
        self.iterations += 1
    def rate(self):
        elapsed_time = (time.perf_counter() - self.start_time)
        return self.iterations / elapsed_time if elapsed_time > 0 else 0

class VideoStream:
    """Class for grabbing frames from CV2 video capture in a dedicated thread."""
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False
    def start(self):
        Thread(target=self.get, args=()).start()
        return self
    def get(self):
        while not self.stopped:
            (self.grabbed, self.frame) = self.stream.read()
        self.stream.release() 
    def stop_process(self):
        self.stopped = True

# =================================================================
# --- OCR & CHECK FUNCTIONS ---
# =================================================================

def run_ocr_model(roi_img, reader):
    """Runs EasyOCR on the ROI image (array) and returns cleaned text."""
    try:
        results = reader.readtext(roi_img, 
                                  allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', 
                                  detail=0)
        if results:
            text = "".join(results)
            cleaned_text = text.strip().replace('\n', '').replace(' ', '').upper()
            return cleaned_text
        else:
            return "NO_TEXT_FOUND"
    except Exception as e:
        return f"EASYOCR_ERROR: {e}"

def check_stolen_list(plate_number: str, df: pd.DataFrame):
    """Checks the recognized plate against the DataFrame of stolen vehicles."""
    if df is None:
        return "LIST_ERROR"

    cleaned_plate = plate_number.strip().replace(' ', '').upper()
    is_stolen = df[df[PLATE_COLUMN_NAME] == cleaned_plate].shape[0] > 0
    
    if is_stolen:
        return "!!! STOLEN VECILE FOUND !!!"
    else:
        return "CLEAN"

# =================================================================
# --- MAIN DISPLAY LOOP ---
# =================================================================

if __name__ == '__main__':
    
    video_stream = VideoStream(src=0).start()
    rate_counter = RateCounter().start()
    
    # Persistent variables for state tracking
    last_ocr_time = 0 
    current_recognized_text = "Scanning..."
    plate_status = "READY"
    last_processed_plate = "" 
    
    print("\nANPR System with Automatic Capture Active.")

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            video_stream.stop_process()
            print("\nANPR stream stopped.")
            break
        
        if not video_stream.grabbed: time.sleep(0.1); continue

        img = video_stream.frame.copy() 
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        plates = plate_cascade.detectMultiScale(img_gray, 1.1, 4)
        
        found_plate = False
        img_roi_color = None
        
        # --- RESET State ---
        display_text = current_recognized_text
        display_status = plate_status

        # If no plate is seen, reset the displayed text/status to default
        if len(plates) == 0:
            display_text = "Scanning..."
            display_status = "READY"
        
        # --- LOOP THROUGH DETECTIONS ---
        for (x,y,w,h) in plates:
            area = w * h

            if area > MIN_AREA:
                found_plate = True
                
                # --- Drawing & Extraction ---
                status_color = (0, 0, 255) if display_status == "!!! STOLEN VECILE FOUND !!!" else (0, 255, 0)
                cv2.rectangle(img, (x,y), (x+w, y+h), status_color, 2)
                
                padding = 5
                y_start = max(0, y - padding); y_end = min(img.shape[0], y + h + padding)
                x_start = max(0, x - padding); x_end = min(img.shape[1], x + w + padding)
                img_roi_color = img[y_start:y_end, x_start:x_end]
                
                # Display status feedback
                cv2.putText(img, display_status, (x, y - 10), cv2.FONT_HERSHEY_DUPLEX, 0.7, status_color, 2)
                cv2.putText(img, display_text, (x, y + h + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                cv2.imshow("ROI", img_roi_color)

                
                # --- AUTOMATIC PROCESSING TRIGGER (Main Logic) ---
                time_since_last_ocr = time.time() - last_ocr_time
                
                # Only trigger if the plate is large enough AND we've waited for the cooldown
                if area > TRIGGER_AREA and time_since_last_ocr > COOLDOWN_TIME:
                    
                    # 1. OCR
                    recognized_text = run_ocr_model(img_roi_color, reader)
                    
                    if recognized_text not in ["NO_TEXT_FOUND", "EASYOCR_ERROR"] and recognized_text != last_processed_plate:
                        
                        # 2. CHECK STATUS
                        plate_status = check_stolen_list(recognized_text, stolen_df)
                        current_recognized_text = recognized_text
                        last_processed_plate = recognized_text
                        last_ocr_time = time.time() # Reset cooldown timer
                        
                        # 3. SAVE IMAGE (Only if plate is found and verified)
                        timestamp = int(time.time() * 1000)
                        save_path = os.path.join(PLATE_SAVE_DIR, f"plate_{recognized_text}_{plate_status}_{timestamp}.png")
                        cv2.imwrite(save_path, img_roi_color)
                        
                        # 4. Print to Terminal
                        print("="*40)
                        print(f"AUTOMATIC CAPTURE -> PLATE: {recognized_text} | STATUS: {plate_status}")
                        print(f"Image saved to: {save_path}")
                        print("="*40)

                        # Flash status update on the main window (briefly show the final result)
                        cv2.rectangle(img, (0,200), (640,300), (0,255,0), cv2.FILLED)
                        cv2.putText(img, f"STATUS: {plate_status}", (50, 265), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1.2, (0, 0, 255), 2)
                        cv2.imshow("Results",img)
                        cv2.waitKey(200) 
                        
                    elif recognized_text == last_processed_plate:
                         # Still seeing the same plate, restart cooldown timer
                         last_ocr_time = time.time() 
                         plate_status = display_status # Keep current status
                
                break # Process only the most confident detection

        # --- DISPLAY FRAME RATE & RESULTS ---
        cv2.putText(img, f"{int(rate_counter.rate())} FPS", (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)
        cv2.imshow("Result", img)
        
        rate_counter.increment()

    cv2.destroyAllWindows()