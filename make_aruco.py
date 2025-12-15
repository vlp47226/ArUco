import cv2
import cv2.aruco as aruco
import numpy as np

def generate_marker(marker_id, file_name):
    # 1. Choose the Dictionary (Must match your detection script)
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)
    
    # 2. Define pixel size
    # 1000x1000 pixels is high res enough for crisp printing
    marker_size_pixels = 1000 
    
    # 3. Generate the Marker
    # The function returns the marker image as a numpy array
    marker_image = aruco.generateImageMarker(aruco_dict, marker_id, marker_size_pixels)
    
    # 4. Save to file
    cv2.imwrite(file_name, marker_image)
    print(f"Generated: {file_name}")

if __name__ == "__main__":
    # Generate ID 1
    generate_marker(1, "marker_id_1.png")
    
    # Generate ID 2
    generate_marker(2, "marker_id_2.png")
    
    print("Done! Check your folder for the images.")