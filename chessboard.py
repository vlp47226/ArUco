from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.units import mm

def create_chessboard_pdf():
    # --- CONFIGURATION ---
    # Standard OpenCV pattern: 9x6 inner corners = 10x7 squares
    ROWS = 7
    COLS = 10
    SQUARE_SIZE = 25 * mm  # 25mm (2.5cm) squares are standard
    FILENAME = "calibration_chessboard.pdf"
    
    # Setup PDF
    c = canvas.Canvas(FILENAME, pagesize=A4)
    page_width, page_height = A4

    # Calculate starting position to center the board
    board_width = COLS * SQUARE_SIZE
    board_height = ROWS * SQUARE_SIZE
    
    start_x = (page_width - board_width) + 165
    start_y = (page_height - board_height) - 245

    print(f"Generating {FILENAME}...")

    # Draw the squares
    for row in range(COLS):
        for col in range(ROWS):
            # We only draw black squares.
            # If row+col is even (or odd), draw black.
            if (row + col) % 2 == 1:
                x = start_x + (col * SQUARE_SIZE)
                y = start_y + (row * SQUARE_SIZE)
                
                # Draw filled rectangle
                c.rect(x, y, SQUARE_SIZE, SQUARE_SIZE, fill=1, stroke=0)

    # Add Text Instructions
    c.setFont("Helvetica", 12)
    c.drawString(start_x, start_y - 15 * mm, f"Square Size: {SQUARE_SIZE/mm}mm")
    c.drawString(start_x, start_y - 22 * mm, "Grid: 10x7 squares (9x6 internal corners)")
    c.drawString(start_x, start_y - 29 * mm, "Print at 100% / Actual Size. Do NOT 'Fit to Page'.")

    c.save()
    print("Success! Print this file at 100% scale.")

if __name__ == "__main__":
    create_chessboard_pdf()