import cv2
import cv2.aruco as aruco
import os
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm

'''
How to Print Correctly
Open the generated PDF.

Go to Print Settings.

Look for "Scale" or "Page Sizing."

Select "Actual Size" or "100%" (Do not select "Fit to Page").

After printing, use a ruler to verify the black square is exactly 10cm.
'''

def create_calibrated_pdf():
    # --- CONFIGURATION ---
    MARKER_SIZE_CM = 17.5   # The size of the black square edge
    PDF_FILENAME = f'aruco_markers_{int(MARKER_SIZE_CM)}cm.pdf'
    
    # 1. Generate the Marker Images (High Res) using OpenCV
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)
    
    # We generate temporary image files to load into the PDF
    img_names = []
    for m_id in [1, 2]: # Generating ID 1 and ID 2
        img = aruco.generateImageMarker(aruco_dict, m_id, 1000)
        fname = f"temp_marker_{m_id}.png"
        cv2.imwrite(fname, img)
        img_names.append((m_id, fname))

    # 2. Setup the PDF Canvas
    c = canvas.Canvas(PDF_FILENAME, pagesize=A4)
    width, height = A4 # Dimensions of the page
    
    print(f"Generating PDF: {PDF_FILENAME}...")

    # Calculate position
    # We want to center them horizontally
    marker_size_pts = MARKER_SIZE_CM * 10 * mm # Convert cm to PDF points
    x_pos = (width - marker_size_pts) / 2
    
    current_y = height - 15 * mm - marker_size_pts # Start near top

    # 3. Draw Markers on PDF
    for m_id, fname in img_names:
        # Draw the image
        # 'width' and 'height' here force the image to be exactly 10cm physical size
        c.drawImage(fname, x_pos, current_y, width=marker_size_pts, height=marker_size_pts)
        
        # Draw a border rectangle (for cutting reference, giving white padding)
        # We add 1cm padding on all sides
        padding = 10 * mm
        c.setLineWidth(1)
        c.rect(x_pos - padding, current_y - padding, 
               marker_size_pts + 2*padding, marker_size_pts + 2*padding)
        
        # Add Label Text
        c.setFont("Helvetica", 12)
        c.drawString(x_pos, current_y - padding - 15, f"ID: {m_id} | Size: {MARKER_SIZE_CM}cm")
        #c.drawString(x_pos, current_y - padding - 30, "Do NOT scale when printing. Select 'Actual Size'.")

        # Move down for the next marker
        c.showPage()
        #current_y -= (marker_size_pts + 30 * mm)

    c.save()

    # Cleanup temp files
    for _, fname in img_names:
        os.remove(fname)

    print("Success! Open the PDF and print.")

if __name__ == "__main__":
    create_calibrated_pdf()