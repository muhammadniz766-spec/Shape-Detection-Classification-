import cv2
import numpy as np
import argparse
import os

def classify_shape(contour):
    """Classify a contour using polygon approximation and circularity."""
    area = cv2.contourArea(contour)
    if area < 500:
        return None

    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return None

    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    vertices = len(approx)

    if vertices == 3:
        return "Triangle"
    elif vertices == 4:
        x, y, w, h = cv2.boundingRect(approx)
        ratio = w / float(h)
        return "Square" if 0.90 <= ratio <= 1.10 else "Rectangle"
    elif vertices == 5:
        return "Pentagon"
    elif vertices == 6:
        return "Hexagon"
    else:
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity > 0.78:
            return "Circle"
        return "Oval"


def detect_shapes(frame):
    output = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    count = 0
    for contour in contours:
        shape = classify_shape(contour)
        if shape is None:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        cv2.drawContours(output, [contour], -1, (0, 200, 0), 2)
        cv2.rectangle(output, (x, y), (x + w, y + h), (255, 120, 0), 2)
        cv2.putText(
            output, shape, (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2
        )
        count += 1

    cv2.putText(
        output, f"Shapes detected: {count}", (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2
    )
    return output


def process_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(
            f"Image could not be opened: {image_path}. Check the file path."
        )
    result = detect_shapes(image)
    cv2.imshow("Shape Detection and Classification", result)
    print("Press any key on the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_webcam(camera_index=0):
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(
            "Camera could not be opened. Check camera permission or use --image."
        )

    print("Webcam started. Press Q to quit.")
    while True:
        ok, frame = camera.read()
        if not ok:
            print("Could not read a frame from the camera.")
            break

        result = detect_shapes(frame)
        cv2.imshow("Shape Detection and Classification - Press Q to quit", result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Detect and classify basic geometric shapes."
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="Path to an image file. If omitted, webcam is used."
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Webcam index (default: 0)."
    )
    args = parser.parse_args()

    if args.image:
        process_image(args.image)
    else:
        process_webcam(args.camera)


if __name__ == "__main__":
    main()
