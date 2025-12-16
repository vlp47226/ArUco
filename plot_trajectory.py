import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from datetime import datetime
import numpy as np

def create_trajectory_video():
    # --- CONFIGURATION ---
    CSV_FILE = 'tracking_data.csv'
    OUTPUT_VIDEO = 'trajectory_output_matplotlib.mp4'
    
    # Setup IDs to track (Colors for the plot)
    TRACK_IDS = {
        1: {'color': 'blue', 'label': 'ID 1'},
        2: {'color': 'red', 'label': 'ID 2'}
    }
    
    print(f"Reading {CSV_FILE}...")
    try:
        df = pd.read_csv(CSV_FILE)
    except FileNotFoundError:
        print("Error: CSV file not found. Please run the recorder script first.")
        return

    # 1. PREPROCESS DATA
    # Convert string timestamps to datetime objects
    # Format matches the one from our recorder: %H:%M:%S.%f
    df['dt'] = pd.to_datetime(df['Timestamp'], format='%H:%M:%S.%f')
    
    # Calculate time elapsed in seconds from the start
    start_time = df['dt'].iloc[0]
    df['time_sec'] = (df['dt'] - start_time).dt.total_seconds()

    # Determine Plot Limits (Fixed limits prevent the camera from 'jumping' around)
    # We add a 0.5m buffer around the min/max movement
    x_min, x_max = df['X_pos'].min() - 0.5, df['X_pos'].max() + 0.5
    z_min, z_max = df['Z_pos'].min() - 0.5, df['Z_pos'].max() + 0.5

    # --- 2. SETUP PLOT ---
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Set the Top-Down View labels
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(z_min, z_max)
    ax.set_xlabel('X Position (Left/Right) [m]')
    ax.set_ylabel('Z Position (Depth/Distance) [m]')
    ax.set_title(f'ArUco Trajectory Replay')
    ax.grid(True, linestyle='--', alpha=0.6)

    # Initialize empty lines for each ID
    lines = {}
    points = {} # To show the current "head" of the line
    
    for mid, props in TRACK_IDS.items():
        # Line plot (The history path)
        line, = ax.plot([], [], lw=2, color=props['color'], label=props['label'])
        # Point plot (The current position dot)
        point, = ax.plot([], [], 'o', color=props['color'])
        
        lines[mid] = line
        points[mid] = point
        
    ax.legend()
    
    # Store history of coordinates for the animation loop
    # Structure: history[id] = {'x': [], 'z': []}
    history = {mid: {'x': [], 'z': []} for mid in TRACK_IDS}

    # Add a time counter text
    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)

    print(f"Generating animation ({len(df)} frames)... this may take a minute...")

    # --- 3. ANIMATION LOOP ---
    def update(frame_idx):
        # Get the data for the current row
        row = df.iloc[frame_idx]
        current_id = int(row['ID'])
        current_time = row['time_sec']
        
        # Add new data to history if it's an ID we are tracking
        if current_id in history:
            history[current_id]['x'].append(row['X_pos'])
            history[current_id]['z'].append(row['Z_pos'])
        
        # Update ALL lines (so they persist)
        for mid in TRACK_IDS:
            # Update data
            lines[mid].set_data(history[mid]['x'], history[mid]['z'])
            
            # Update the "head" dot if we have data
            if history[mid]['x']:
                points[mid].set_data([history[mid]['x'][-1]], [history[mid]['z'][-1]])

        time_text.set_text(f"Time: {current_time:.2f}s")
        return list(lines.values()) + list(points.values()) + [time_text]

    # Create Animation
    # Interval = 33ms (~30fps), though saving to file uses 'fps' param below
    ani = animation.FuncAnimation(fig, update, frames=len(df), interval=33, blit=True)

    # --- 4. SAVE VIDEO ---
    # Use 'ffmpeg' for mp4. If you lack ffmpeg, change file extension to .gif and writer='pillow'
    try:
        ani.save(OUTPUT_VIDEO, writer='ffmpeg', fps=30)
        print(f"Done! Saved to {OUTPUT_VIDEO}")
    except Exception as e:
        print(f"Error saving video: {e}")
        print("Tip: If you don't have ffmpeg, try changing the filename to .gif in the code.")

    plt.close()

if __name__ == "__main__":
    create_trajectory_video()