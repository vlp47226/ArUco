import numpy as np
import cv2
import glob
import time

def calibrate_camera():
    # --- CONFIGURATION ---
    # Dimensions of the chessboard corners (width - 1, height - 1)
    # If your board is 10x7 squares, the inner corners are 9x6.
    CHECKERBOARD = (9, 6)
    
    # Termination criteria for refining corner locations
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # Prepare object points, like (0,0,0), (1,0,0), (2,0,0) ...
    # This represents the "ideal" grid in the real world
    objp = np.zeros((1, CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[0,:,:2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

    # Arrays to store object points and image points from all the images.
    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane.
    VIDEO_PATH = "20190625_193016.mp4"
    cap = cv2.VideoCapture(VIDEO_PATH)
    print(f"Searching for chessboard with dimensions {CHECKERBOARD}...")
    print("Press 'c' to capture a frame. Capture at least 15 frames.")
    print("Press 'q' when finished capturing to calculate calibration.")

    count = 0

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Frame width: {frame_width}")
    print(f"Frame height: {frame_height}")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Find the chess board corners
        ret_corners, corners = cv2.findChessboardCorners(
            gray, 
            CHECKERBOARD, 
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        display_frame = frame.copy()

        # If found, add object points, image points
        #if ret_corners:
            # Draw and display the corners
            #cv2.drawChessboardCorners(display_frame, CHECKERBOARD, corners, ret_corners)
            #cv2.putText(display_frame, "Board Detected! Press 'c' to save", (20, 50), 
         #               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        #cv2.putText(display_frame, f"Captured: {count}", (20, frame_width - 20), 
        #            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        #cv2.imshow('Calibration', display_frame)

        key = cv2.waitKey(1)
        
        # Capture logic
        if ret_corners:
            objpoints.append(objp)
            
            # Refine corner locations for higher accuracy
            corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
            imgpoints.append(corners2)
            
            count += 1
            print(f"Snapshot {count} captured!")
            time.sleep(0.5) # Pause briefly to prevent accidental double taps

        # Quit and Run Calculation logic
        if key & 0xFF == ord('q'):
            if count < 10:
                print("Please capture at least 10 images for accurate results.")
            else:
                break

    cap.release()
    cv2.destroyAllWindows()

    if count >= 10:
        print("Calibrating camera... this might take a moment...")
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

        print("\n--- CALIBRATION SUCCESSFUL ---")
        print("Copy these arrays into your tracking script:\n")
        
        # Formatting output for easy copy-paste
        print("camera_matrix = np.array([")
        for row in mtx:
            print(f"    [{row[0]:.4f}, {row[1]:.4f}, {row[2]:.4f}],")
        print("], dtype=np.float32)")
        
        print("\ndist_coeffs = np.array([")
        print(f"    [{dist[0][0]:.4f}, {dist[0][1]:.4f}, {dist[0][2]:.4f}, {dist[0][3]:.4f}, {dist[0][4]:.4f}]")
        print("], dtype=np.float32)")
        
        # Calculate Reprojection Error (Quality Check)
        mean_error = 0
        for i in range(len(objpoints)):
            imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
            error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2)/len(imgpoints2)
            mean_error += error
        print(f"\nTotal Reprojection Error: {mean_error/len(objpoints):.4f} (Closer to 0 is better)")

if __name__ == "__main__":
    calibrate_camera()