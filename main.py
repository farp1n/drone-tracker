import argparse
import cv2
import matplotlib.pyplot as plt
import numpy as np


VIDEO_PATH = "Відео 2.mp4"


def create_csrt_tracker():
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    return None


class DroneTracker:
    def __init__(
        self,
        video_path: str,
        width: int = 640,
        height: int = 480,
        temp_threshold: int = 200,
        min_area: int = 50,
        max_area: int = 5000,
    ):
        self.temp_threshold = temp_threshold
        self.min_area = min_area
        self.max_area = max_area
        self.width = width
        self.height = height
        self.frame_center = (width // 2, height // 2)

        self.trajectory: list[tuple[int, int]] = []
        self.deviation: list[tuple[int, int]] = []

        self.kalman = cv2.KalmanFilter(4, 2)
        self.kalman.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], np.float32
        )
        self.kalman.transitionMatrix = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            np.float32,
        )
        self.kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kalman_initialized = False

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Не вдалося відкрити відео: {video_path}")

        self.tracker = None
        self.tracking = False

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def filter_by_shape(self, contour: np.ndarray) -> bool:
        peri = cv2.arcLength(contour, True)
        area = cv2.contourArea(contour)
        if peri == 0 or area == 0:
            return False
        circularity = (4 * np.pi * area) / (peri * peri)
        return 0.7 < circularity < 1.2

    def detect_drone(self, frame: np.ndarray) -> list[np.ndarray]:
        processed = self.preprocess_frame(frame)
        _, thresh = cv2.threshold(processed, self.temp_threshold, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_DILATE, kernel)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        return [
            contour
            for contour in contours
            if self.min_area < cv2.contourArea(contour) < self.max_area
            and self.filter_by_shape(contour)
        ]

    def update_kalman(self, cx: int, cy: int) -> tuple[int, int]:
        measurement = np.array([[np.float32(cx)], [np.float32(cy)]])
        if not self.kalman_initialized:
            self.kalman.statePre = np.array(
                [[np.float32(cx)], [np.float32(cy)], [0.0], [0.0]], np.float32
            )
            self.kalman.statePost = self.kalman.statePre.copy()
            self.kalman_initialized = True
        else:
            self.kalman.predict()
            self.kalman.correct(measurement)

        prediction = self.kalman.predict()
        return int(prediction[0, 0]), int(prediction[1, 0])

    def track_drone(self, frame: np.ndarray):
        drone_contours = self.detect_drone(frame)

        if drone_contours:
            largest_contour = max(drone_contours, key=cv2.contourArea)
            moments = cv2.moments(largest_contour)
            if moments["m00"] != 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
                pred_x, pred_y = self.update_kalman(cx, cy)

                self.trajectory.append((pred_x, pred_y))
                self.deviation.append((pred_x - self.frame_center[0], pred_y - self.frame_center[1]))

                if not self.tracking:
                    tracker = create_csrt_tracker()
                    if tracker is not None:
                        bbox = cv2.boundingRect(largest_contour)
                        tracker.init(frame, bbox)
                        self.tracker = tracker
                        self.tracking = True

                return (pred_x, pred_y), largest_contour

        if self.kalman_initialized:
            prediction = self.kalman.predict()
            pred_x, pred_y = int(prediction[0, 0]), int(prediction[1, 0])
            self.trajectory.append((pred_x, pred_y))
            self.deviation.append((pred_x - self.frame_center[0], pred_y - self.frame_center[1]))
            return (pred_x, pred_y), None

        return None, None

    def get_smooth_trajectory(self, window_size: int = 5) -> list[tuple[int, int]]:
        """Згладжування траєкторії ковзним середнім."""
        if len(self.trajectory) < window_size:
            return self.trajectory
        smooth = []
        half = window_size // 2
        for i in range(len(self.trajectory)):
            window = self.trajectory[max(0, i - half) : min(len(self.trajectory), i + half + 1)]
            avg_x = int(np.mean([pt[0] for pt in window]))
            avg_y = int(np.mean([pt[1] for pt in window]))
            smooth.append((avg_x, avg_y))
        return smooth

    def run(self, show_plot: bool = True) -> None:
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break

                frame = cv2.resize(frame, (self.width, self.height))
                center, contour = self.track_drone(frame)

                if center and contour is not None:
                    cv2.circle(frame, center, 5, (0, 255, 0), -1)
                    cv2.drawContours(frame, [contour], -1, (0, 255, 0), 2)

                    smooth_trajectory = self.get_smooth_trajectory()
                    for i in range(1, len(smooth_trajectory)):
                        cv2.line(frame, smooth_trajectory[i - 1], smooth_trajectory[i], (255, 0, 0), 2)

                    cv2.putText(
                        frame,
                        "Tracking Drone",
                        (center[0] + 10, center[1]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        2,
                    )

                    dev_x, dev_y = self.deviation[-1]
                    cv2.putText(
                        frame,
                        f"Deviation: X={dev_x} Y={dev_y}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

                if self.tracking and self.tracker is not None:
                    success, bbox = self.tracker.update(frame)
                    if success:
                        x, y, w, h = [int(v) for v in bbox]
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    else:
                        self.tracker = None
                        self.tracking = False

                cv2.imshow("Відстеження Дрона", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            self.cap.release()
            cv2.destroyAllWindows()

        if show_plot:
            self.plot_deviation()

    def plot_deviation(self) -> None:
        if not self.deviation:
            print("Немає даних для побудови графіків відхилення.")
            return

        dev_x, dev_y = zip(*self.deviation)
        frames = range(len(dev_x))

        plt.figure(figsize=(12, 6))

        plt.subplot(2, 1, 1)
        plt.plot(frames, dev_x, label="Deviation X", color="blue")
        plt.axhline(0, color="black", linewidth=0.5)
        plt.title("Відхилення дрона від центру кадру по X")
        plt.xlabel("Кадри")
        plt.ylabel("Відхилення (пікселі)")
        plt.legend()
        plt.grid(True)

        plt.subplot(2, 1, 2)
        plt.plot(frames, dev_y, label="Deviation Y", color="green")
        plt.axhline(0, color="black", linewidth=0.5)
        plt.title("Відхилення дрона від центру кадру по Y")
        plt.xlabel("Кадри")
        plt.ylabel("Відхилення (пікселі)")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Прототип відстеження дрона на відео.")
    parser.add_argument("--video", default=VIDEO_PATH, help="Шлях до тестового відео.")
    parser.add_argument("--width", type=int, default=640, help="Ширина кадру для обробки.")
    parser.add_argument("--height", type=int, default=480, help="Висота кадру для обробки.")
    parser.add_argument("--threshold", type=int, default=200, help="Поріг яскравості/тепла.")
    parser.add_argument("--no-plot", action="store_true", help="Не будувати графіки після завершення.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tracker = DroneTracker(
        video_path=args.video,
        width=args.width,
        height=args.height,
        temp_threshold=args.threshold,
    )
    tracker.run(show_plot=not args.no_plot)


if __name__ == "__main__":
    main()
