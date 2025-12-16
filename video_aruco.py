import cv2
import cv2.aruco as aruco
import numpy as np

def analyze_video_accuracy():
    # --- 1. CONFIGURATION ---
    VIDEO_PATH = 'aruco_test_walk.mp4'  # Replace with your video file
    KNOWN_DISTANCE = 2.0                # The real-world distance (meters)
    MARKER_SIZE = 0.175                  # The real size of the printed marker (meters)
    ARUCO_DICT_TYPE = aruco.DICT_5X5_100

    # --- 2. CALIBRATION DATA ---
    # (Use your 'calibrate_camera.py' output here for real results)
    # Using dummy values for now so the code runs:
    #camera_matrix = np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1]], dtype=float)
    #dist_coeffs = np.zeros((5, 1))
    camera_matrix = np.array([
                [3474.0428, 0.0000, 1926.9012],
                [0.0000, 3520.3273, 1197.3080],
                [0.0000, 0.0000, 1.0000],
        ], dtype=np.float32)

    dist_coeffs = np.array([
            [0.6970, -6.3136, 0.0139, -0.0046, 20.2524]
        ], dtype=np.float32)

    # --- 3. SETUP ---
    cap = cv2.VideoCapture(VIDEO_PATH)
    aruco_dict = aruco.getPredefinedDictionary(ARUCO_DICT_TYPE)
    parameters = aruco.DetectorParameters()

    # Playback control variables
    paused = False
    current_frame_index = 0
    measurements = []

    print("--- VIDEO ANALYZER CONTROLS ---")
    print("[SPACE] : Pause / Play")
    print("[ . ]   : Next Frame (only when paused)")
    print("[ m ]   : Measure/Save current frame data")
    print("[ q ]   : Quit")
    print("-------------------------------")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of video reached.")
                break
            current_frame_index += 1
        else:
            # If paused, we just keep showing the last read frame
            # We don't read new frames from 'cap'
            pass

        # We work on a copy to avoid drawing over the original permanently
        display_frame = frame.copy()
        gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)

        # Detect
        corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

        if ids is not None:
            aruco.drawDetectedMarkers(display_frame, corners, ids)
            
            # Estimate Pose
            rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(corners, MARKER_SIZE, camera_matrix, dist_coeffs)
            
            # Draw Axis and Info for the FIRST detected marker
            aruco.drawFrameAxes(display_frame, camera_matrix, dist_coeffs, rvecs[0], tvecs[0], MARKER_SIZE)
            
            # Extract Z (Depth)
            x, y, z = tvecs[0][0]
            
            # Calculate total Euclidean distance
            calculated_distance = np.sqrt(x**2 + y**2 + z**2)
            
            # Display info
            info_text = f"Frame: {current_frame_index} | Z-Depth: {z:.3f}m | Total Dist: {calculated_distance:.3f}m"
            cv2.putText(display_frame, info_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Measurement Logic (Triggered by user key)
            key_press = cv2.waitKey(30) & 0xFF # Wait 30ms for input
            
            if key_press == ord('m'):
                print(f"Recorded Frame {current_frame_index}: {calculated_distance:.4f} meters")
                measurements.append(calculated_distance)

        else:
            # No marker found
            cv2.putText(display_frame, "No Marker Detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            key_press = cv2.waitKey(30) & 0xFF

        # Show the frame
        cv2.imshow('Video Analyzer', display_frame)

        # --- CONTROLS ---
        # Toggle Pause
        if key_press == ord(' '):
            paused = not paused
            print(f"{'Paused' if paused else 'Resumed'}")
        
        # Next Frame (only if paused)
        elif key_press == ord('.') and paused:
            ret, frame = cap.read()
            if ret:
                current_frame_index += 1
            else:
                print("End of video.")
                break

        # Quit
        elif key_press == ord('q'):
            break

    # --- SUMMARY ---
    cap.release()
    cv2.destroyAllWindows()

    if measurements:
        avg_meas = np.mean(measurements)
        error = avg_meas - KNOWN_DISTANCE
        print("\n--- TEST SUMMARY ---")
        print(f"Target Distance: {KNOWN_DISTANCE} m")
        print(f"Recorded Samples: {len(measurements)}")
        print(f"Average Measured: {avg_meas:.4f} m")
        print(f"Error: {error:.4f} m ({(error*100):.2f} cm)")
        print(f"Accuracy: {100 - (abs(error)/KNOWN_DISTANCE*100):.2f}%")
    else:
        print("\nNo measurements taken.")

if __name__ == "__main__":
    analyze_video_accuracy()