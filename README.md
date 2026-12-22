# Shape Detection and Classification

## Project overview
This Python project detects basic geometric shapes in an image or live webcam feed.
It can label triangles, squares, rectangles, pentagons, hexagons, circles, and ovals.

## Requirements
- Python 3.9 or newer
- Visual Studio Code
- Packages: `opencv-python`, `numpy`
- A webcam (only if you want to use live camera mode)

## Setup in VS Code
1. Extract this ZIP file (or clone the repository).
2. Open the `Shape_Detection_and_Classification` folder in VS Code.
3. Open **Terminal > New Terminal**.
4. (Optional but recommended) Create a virtual environment:
   - Windows: `python -m venv .venv`
   - Activate: `.venv\Scripts\activate`
5. Install libraries:
   ```bash
   python -m pip install -r requirements.txt