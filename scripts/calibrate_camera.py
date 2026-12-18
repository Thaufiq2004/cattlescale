"""
calibrate_camera.py
--------------------
One-time calibration helper for the FIXED camera at your collection
point. Since the camera never moves, you only need to do this once.

How to use:
  1. Place a reference object of KNOWN LENGTH (e.g. a 100 cm stick or
     marked board) at the exact spot where cattle will stand, in view
     of the camera.
  2. Take a photo with the same camera/position you'll use for cattle.
  3. Run this script and click on the two ends of the reference object
     when prompted.
  4. It prints the pixels_per_cm value — copy that into config.yaml
     under calibration.pixels_per_cm.

Usage:
    python scripts/calibrate_camera.py --image path/to/reference_photo.jpg --length_cm 100
"""
import cv2
import argparse

clicked_points = []


def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicked_points) < 2:
        clicked_points.append((x, y))
        print(f"Point {len(clicked_points)}: ({x}, {y})")


def main():
    parser = argparse.ArgumentParser(description="Calibrate pixels-per-cm from a reference photo.")
    parser.add_argument("--image", required=True, help="Path to reference object photo")
    parser.add_argument("--length_cm", required=True, type=float,
                         help="Real-world length of the reference object, in cm")
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    print("\nClick on the TWO ENDS of the reference object in the window that opens.")
    print("Press any key after clicking both points to finish.\n")

    cv2.namedWindow("Calibration - click 2 points, then press any key", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Calibration - click 2 points, then press any key", click_event)

    while True:
        display = image.copy()
        for pt in clicked_points:
            cv2.circle(display, pt, 6, (0, 0, 255), -1)
        cv2.imshow("Calibration - click 2 points, then press any key", display)
        key = cv2.waitKey(20)
        if key != -1 or len(clicked_points) >= 2:
            cv2.waitKey(0)
            break

    cv2.destroyAllWindows()

    if len(clicked_points) < 2:
        print("Calibration cancelled — fewer than 2 points were clicked.")
        return

    (x1, y1), (x2, y2) = clicked_points
    pixel_distance = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    pixels_per_cm = pixel_distance / args.length_cm

    print(f"\nMeasured pixel distance : {pixel_distance:.1f} px")
    print(f"Reference length        : {args.length_cm} cm")
    print(f"==> pixels_per_cm       : {pixels_per_cm:.3f}")
    print(f"\nCopy this value into config.yaml under calibration.pixels_per_cm")


if __name__ == "__main__":
    main()
