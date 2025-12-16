import cv2
import cv2.aruco as aruco
import numpy as np
import math
import csv
from datetime import datetime

def get_orientation(rvec):
    # 1. Convert the rotation vector (Rodrigues) to a rotation matrix
    R, _ = cv2.Rodrigues(rvec)
    
    # 2. Calculate Euler Angles from the Rotation Matrix
    # We use the standard decomposition order (XYZ or ZYX). 
    # This math extracts the angles assuming a standard camera coordinate system.
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0

    # 3. Convert Radians to Degrees
    pitch = np.degrees(x)
    yaw = np.degrees(y)
    roll = np.degrees(z)
    
    return pitch, yaw, roll


def track_and_log():
    # --- 1. CONFIGURATION ---
    ARUCO_DICT_TYPE = aruco.DICT_5X5_100
    
    # Map IDs to real-world sizes (in meters)
    marker_sizes = {
        1: 0.175, # ID 1 is 20cm
        2: 0.175  # ID 2 is 5cm
    }
    default_size = 0.175 

    # --- 2. SETUP CSV LOGGING ---
    filename = "tracking_data.csv"
    VIDEO_FILENAME = "tracking_output.mp4"
    csv_file = open(filename, mode='w', newline='')
    csv_writer = csv.writer(csv_file)
    
    # Write the Header Row
    header = ["Timestamp", "ID", "Distance_m", "Yaw_deg", "Pitch_deg", "Roll_deg", "X_pos", "Y_pos", "Z_pos"]
    csv_writer.writerow(header)
    print(f"Logging data to {filename}...")

    # --- 3. CAMERA SETUP ---
    VIDEO_PATH = "20190625_211250.mp4"
    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = 60.0 # Standard webcam FPS

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(VIDEO_FILENAME, fourcc, fps, (frame_width, frame_height))
    
    # Define dictionary
    aruco_dict = aruco.getPredefinedDictionary(ARUCO_DICT_TYPE)
    parameters = aruco.DetectorParameters()

    # --- CALIBRATION DATA (PASTE YOURS HERE) ---
    # If uncalibrated, we use this dummy estimation:
    ret, frame = cap.read()
    size = frame.shape
    focal_length = size[1]
    center = (size[1] / 2, size[0] / 2)
    
    # REPLACE THESE WITH YOUR CALIBRATION RESULTS FOR ACCURACY
    camera_matrix = np.array([
            [3474.0428, 0.0000, 1926.9012],
            [0.0000, 3520.3273, 1197.3080],
            [0.0000, 0.0000, 1.0000],
    ], dtype=np.float32)

    dist_coeffs = np.array([
    [0.6970, -6.3136, 0.0139, -0.0046, 20.2524]
], dtype=np.float32)
    # -------------------------------------------

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

        if ids is not None:
            aruco.drawDetectedMarkers(frame, corners, ids)

            for i, marker_id in enumerate(ids):
                current_size = marker_sizes.get(marker_id[0], default_size)
                
                # Pose Estimation
                rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers([corners[i]], current_size, camera_matrix, dist_coeffs)
                rvec = rvecs[0]
                tvec = tvecs[0]

                # Draw Axis (6DoF)
                cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, current_size)

                # Calculate Angles & Distance
                pitch, yaw, roll = get_orientation(rvec)
                x, y, z = tvec[0]
                distance = np.sqrt(x**2 + y**2 + z**2)
                
                # Timestamp
                current_time = datetime.now().strftime("%H:%M:%S.%f")[:-3]

                # Log to CSV
                data_row = [
                    current_time, marker_id[0], 
                    f"{distance:.3f}", f"{yaw:.1f}", f"{pitch:.1f}", f"{roll:.1f}",
                    f"{x:.3f}", f"{y:.3f}", f"{z:.3f}"
                ]
                csv_writer.writerow(data_row)

                # Visual Overlay
                text = f"ID:{marker_id[0]} Dist:{distance:.2f}m Yaw:{yaw:.0f}"
                cv2.putText(frame, text, (int(corners[i][0][0][0]), int(corners[i][0][0][1]) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # --- SAVE FRAME TO VIDEO FILE ---
        out.write(frame)

        # Display
        cv2.imshow('ArUco Recorder', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    out.release() # Finish saving video
    csv_file.close() # Finish saving CSV
    cv2.destroyAllWindows()
    print("Recording finished.")

if __name__ == "__main__":
    track_and_log()