import cv2
import pytesseract
from PIL import Image
import os

# --- Configuration ---
# You might need to set the path to the Tesseract executable if it's not
# in your system's PATH. Uncomment and update the line below if necessary.
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def extract_text_from_image(image_path):
    """
    Loads an image, preprocesses it, and extracts text using Tesseract OCR.
    """
    print(f"Processing image: {image_path}")
    
    # 1. Load the image using OpenCV
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Could not open or find the image at {image_path}")
        return
        
    # 2. Preprocessing with OpenCV (Optional but highly recommended for better accuracy)
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply a Gaussian blur to reduce noise (helps with poor quality images)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Apply a threshold to convert the image to pure black and white (binary image)
    # The 'cv2.THRESH_OTSU' method automatically determines the optimal threshold value.
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    
    # Display the preprocessed image (optional)
    # cv2.imshow('Processed Image', thresh)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    
    # 3. OCR using Pytesseract
    
    # Tesseract works best with PIL images, so convert the OpenCV image (numpy array)
    # to a PIL Image object.
    pil_img = Image.fromarray(thresh)
    
    # Perform OCR
    # The '-l eng' specifies the English language
    # The '--oem 3' and '--psm 6' are recommended configurations:
    #   - oem 3: Use the default Tesseract engine (LSTM + legacy).
    #   - psm 6: Assume a single block of text (good for documents).
    config = '-l eng --oem 3 --psm 6'
    
    extracted_text = pytesseract.image_to_string(pil_img, config=config)
    
    # 4. Output the result
    print("\n" + "="*50)
    print("        🤖 EXTRACTED TEXT 🤖")
    print("="*50)
    print(extracted_text.strip())
    print("="*50 + "\n")


# --- Main Execution ---

# 📌 IMPORTANT: Change 'my_image.png' to the path of your image file!
image_file_path = 'image.png' 

# Create a dummy image file for demonstration if it doesn't exist
if not os.path.exists(image_file_path):
    print(f"Warning: The file '{image_file_path}' was not found.")
    print("Please replace 'my_image.png' with the path to your actual image.")
    # Exit or provide instructions to the user here
    # For a live run, ensure a real image path is used.
    # The function will still run and print an error.
    
extract_text_from_image(image_file_path)
