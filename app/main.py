import sys
import threading
import time
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from PySide6.QtCore import Qt, QThread, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


@dataclass
class DetectionResult:
    has_target: bool
    bbox: Optional[Tuple[int, int, int, int]]  # x, y, w, h
    target_point: Optional[Tuple[float, float]]


class VideoProcessor(QThread):
    frame_ready = Signal(QImage)

    def __init__(self, camera_index: int = 0):
        super().__init__()
        self.camera_index = camera_index
        self._running = threading.Event()
        self._running.set()
        self._capture: Optional[cv2.VideoCapture] = None

        # Aim parameters controlled from UI
        self._aim_strength = 0.6  # 0..1, fraction of offset applied per frame
        self._smoothness = 0.7    # 0..0.98, exponential smoothing of detection (higher = smoother)
        self._target_zone = "chest"  # or "head"

        # Internal state
        self._smoothed_target: Optional[np.ndarray] = None
        self._aim_point: Optional[np.ndarray] = None

        # Synchronization for parameter updates
        self._param_lock = threading.Lock()

        # Video source management
        self._source_mode = "camera"  # or "file"
        self._video_file: Optional[str] = None

    # ---------------------- Public controls ----------------------
    def update_camera_index(self, index: int) -> None:
        with self._param_lock:
            self.camera_index = index
            # Reopen stream on next loop iteration
            if self._capture is not None:
                self._capture.release()
                self._capture = None

    def update_strength(self, strength01: float) -> None:
        with self._param_lock:
            self._aim_strength = max(0.0, min(1.0, float(strength01)))

    def update_smoothness(self, smooth01: float) -> None:
        with self._param_lock:
            # clamp to a practical range; very close to 1 can stall
            self._smoothness = max(0.0, min(0.98, float(smooth01)))

    def update_target_zone(self, zone: str) -> None:
        with self._param_lock:
            if zone in ("head", "chest"):
                self._target_zone = zone

    def update_source_mode(self, mode: str) -> None:
        with self._param_lock:
            if mode in ("camera", "file"):
                self._source_mode = mode
                if self._capture is not None:
                    self._capture.release()
                    self._capture = None

    def update_video_file(self, path: str) -> None:
        with self._param_lock:
            self._video_file = path
            if self._capture is not None:
                self._capture.release()
                self._capture = None

    def stop(self) -> None:
        self._running.clear()

    # ---------------------- Core thread loop ----------------------
    def run(self) -> None:
        while self._running.is_set():
            if self._capture is None:
                # Open appropriate source
                if self._source_mode == "camera":
                    self._capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                    # Fallback without CAP_DSHOW if not on Windows / not supported
                    if not self._capture.isOpened():
                        self._capture.release()
                        self._capture = cv2.VideoCapture(self.camera_index)
                else:  # file mode
                    if self._video_file:
                        self._capture = cv2.VideoCapture(self._video_file)
                    else:
                        time.sleep(0.05)
                        continue

            ok, frame = self._capture.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue

            detection = self._detect_red_target(frame)

            with self._param_lock:
                aim_strength = self._aim_strength
                smoothness = self._smoothness
                target_zone = self._target_zone

            h, w = frame.shape[:2]
            frame_center = np.array([w / 2.0, h / 2.0], dtype=np.float32)

            if detection.has_target and detection.target_point is not None and detection.bbox is not None:
                x, y, bw, bh = detection.bbox
                cx, cy = detection.target_point

                # Adjust vertical target for head/chest selection
                if target_zone == "head":
                    cy = y + 0.25 * bh
                else:  # chest
                    cy = y + 0.6 * bh

                raw_target = np.array([cx, cy], dtype=np.float32)

                # Initialize smoothing states
                if self._smoothed_target is None:
                    self._smoothed_target = raw_target.copy()
                else:
                    self._smoothed_target = (
                        smoothness * self._smoothed_target + (1.0 - smoothness) * raw_target
                    )

                if self._aim_point is None:
                    self._aim_point = frame_center.copy()
                # Move aim towards smoothed target by strength proportion
                self._aim_point = self._aim_point + aim_strength * (self._smoothed_target - self._aim_point)

                # Draw bbox and target visuals
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
                self._draw_crosshair(frame, tuple(self._aim_point.astype(int)), color=(0, 255, 255))
                cv2.circle(frame, (int(raw_target[0]), int(raw_target[1])), 5, (0, 0, 255), -1)
            else:
                # No target: gently return aim towards center
                if self._aim_point is None:
                    self._aim_point = frame_center.copy()
                else:
                    self._aim_point = self._aim_point + 0.05 * (frame_center - self._aim_point)
                self._smoothed_target = None
                self._draw_crosshair(frame, tuple(self._aim_point.astype(int)), color=(200, 200, 0))

            # Overlay HUD
            # Build source label for HUD
            with self._param_lock:
                if self._source_mode == "camera":
                    src_label = f"Cam {self.camera_index}"
                else:
                    src_label = os.path.basename(self._video_file) if self._video_file else "<no file>"

            self._draw_hud(frame, aim_strength, smoothness, target_zone, src_label)

            # Convert to QImage and emit
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            bytes_per_line = ch * w
            image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            self.frame_ready.emit(image.copy())

        # Cleanup
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    # ---------------------- Helpers ----------------------
    @staticmethod
    def _draw_crosshair(frame: np.ndarray, center: Tuple[int, int], color=(0, 255, 255)) -> None:
        x, y = int(center[0]), int(center[1])
        size = 12
        thickness = 2
        cv2.line(frame, (x - size, y), (x + size, y), color, thickness)
        cv2.line(frame, (x, y - size), (x, y + size), color, thickness)
        cv2.circle(frame, (x, y), 3, color, -1)

    @staticmethod
    def _draw_hud(frame: np.ndarray, strength: float, smooth: float, zone: str, source: str) -> None:
        hud1 = f"Strength: {strength:.2f}  Smooth: {smooth:.2f}  Zone: {zone.title()}"
        hud2 = f"Source: {source}"
        box_w = max(330, 12 * max(len(hud1), len(hud2)))
        cv2.rectangle(frame, (10, 10), (10 + box_w, 10 + 52), (0, 0, 0), -1)
        cv2.putText(frame, hud1, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, hud2, (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1, cv2.LINE_AA)

    def _detect_red_target(self, frame_bgr: np.ndarray) -> DetectionResult:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        # Two ranges for red in HSV (wraparound)
        # Tunable thresholds; S/V threshold kept higher to ignore gray noise
        lower_red1 = np.array([0, 100, 80], dtype=np.uint8)
        upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
        lower_red2 = np.array([170, 100, 80], dtype=np.uint8)
        upper_red2 = np.array([180, 255, 255], dtype=np.uint8)

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)

        # Enhance thin outlines: close small gaps, then dilate a bit to thicken
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.dilate(mask, kernel, iterations=2)

        # Optional: remove tiny noise
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return DetectionResult(False, None, None)

        # Select the largest plausible contour
        h, w = mask.shape[:2]
        min_area = max(150, int(0.0008 * w * h))
        candidates = [c for c in contours if cv2.contourArea(c) >= min_area]
        if not candidates:
            return DetectionResult(False, None, None)

        best = max(candidates, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(best)

        # Compute contour center
        M = cv2.moments(best)
        if M["m00"] == 0:
            cx, cy = x + bw / 2.0, y + bh / 2.0
        else:
            cx = float(M["m10"] / M["m00"]) 
            cy = float(M["m01"] / M["m00"]) 

        return DetectionResult(True, (x, y, bw, bh), (cx, cy))


class VideoWidget(QLabel):
    def __init__(self) -> None:
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setStyleSheet("background: #111;")

    @Slot(QImage)
    def update_image(self, image: QImage) -> None:
        self.setPixmap(QPixmap.fromImage(image).scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        ))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Red Target Tracker (Demo)")
        self.resize(980, 640)

        # Central video area
        self.video_widget = VideoWidget()
        self.setCentralWidget(self.video_widget)

        # Controls
        self.controls = self._build_controls()
        self._dock = QDockWidget("Settings", self)
        self._dock.setWidget(self.controls)
        self._dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._dock)

        # Video processor thread
        self.processor = VideoProcessor(camera_index=self.camera_index_spin.value())
        self.processor.frame_ready.connect(self.video_widget.update_image)
        self.processor.start()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self.processor is not None:
            self.processor.stop()
            self.processor.wait(2000)
        super().closeEvent(event)

    # ---------------------- UI build ----------------------
    def _build_controls(self) -> QWidget:
        container = QWidget()

        form = QFormLayout()

        # Aim strength
        self.strength_spin = QDoubleSpinBox()
        self.strength_spin.setRange(0.0, 1.0)
        self.strength_spin.setSingleStep(0.05)
        self.strength_spin.setValue(0.6)
        self.strength_spin.valueChanged.connect(lambda v: self._on_strength_changed(float(v)))
        form.addRow("Aim strength (0-1)", self.strength_spin)

        # Smoothness
        self.smooth_spin = QDoubleSpinBox()
        self.smooth_spin.setRange(0.0, 0.98)
        self.smooth_spin.setSingleStep(0.02)
        self.smooth_spin.setValue(0.7)
        self.smooth_spin.valueChanged.connect(lambda v: self._on_smooth_changed(float(v)))
        form.addRow("Tracking smoothness (0-0.98)", self.smooth_spin)

        # Target area
        self.target_combo = QComboBox()
        self.target_combo.addItems(["chest", "head"])
        self.target_combo.currentTextChanged.connect(self._on_target_zone_changed)
        form.addRow("Target area", self.target_combo)

        # Input device selector (non-invasive placeholder)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["Mouse + Keyboard", "PS5 Controller"])
        form.addRow("Device", self.device_combo)

        # Camera index
        self.camera_index_spin = QSpinBox()
        self.camera_index_spin.setRange(0, 10)
        self.camera_index_spin.setValue(0)
        self.camera_index_spin.valueChanged.connect(self._on_camera_index_changed)
        form.addRow("Camera index", self.camera_index_spin)

        # Source selection: camera/file
        self.source_combo = QComboBox()
        self.source_combo.addItems(["camera", "file"]) 
        self.source_combo.currentTextChanged.connect(self._on_source_mode_changed)
        form.addRow("Source", self.source_combo)

        self.video_file_btn = QPushButton("Choose video file…")
        self.video_file_btn.clicked.connect(self._on_choose_video_file)
        form.addRow("Video file", self.video_file_btn)

        # Transport buttons
        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.stop_btn = QPushButton("Stop")
        self.start_btn.clicked.connect(self._on_start)
        self.stop_btn.clicked.connect(self._on_stop)
        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.stop_btn)

        # Info
        info = QLabel(
            "This demo tracks red objects (filled or outlined) and shows a smoothed\n"
            "aim point towards the selected body zone. It does not control input\n"
            "devices or interact with other software."
        )
        info.setWordWrap(True)

        group = QGroupBox("Controls")
        group.setLayout(form)

        layout = QVBoxLayout()
        layout.addWidget(group)
        layout.addLayout(btn_row)
        layout.addWidget(info)
        layout.addStretch(1)
        container.setLayout(layout)
        return container

    # ---------------------- Slots ----------------------
    def _on_start(self) -> None:
        if self.processor is None or not self.processor.isRunning():
            self.processor = VideoProcessor(camera_index=self.camera_index_spin.value())
            self.processor.frame_ready.connect(self.video_widget.update_image)
            self._apply_current_params()
            self.processor.start()

    def _on_stop(self) -> None:
        if self.processor is not None and self.processor.isRunning():
            self.processor.stop()
            self.processor.wait(2000)

    def _apply_current_params(self) -> None:
        if self.processor is None:
            return
        self.processor.update_strength(self.strength_spin.value())
        self.processor.update_smoothness(self.smooth_spin.value())
        self.processor.update_target_zone(self.target_combo.currentText())

    def _on_strength_changed(self, value: float) -> None:
        if self.processor is not None:
            self.processor.update_strength(value)

    def _on_smooth_changed(self, value: float) -> None:
        if self.processor is not None:
            self.processor.update_smoothness(value)

    def _on_target_zone_changed(self, text: str) -> None:
        if self.processor is not None:
            self.processor.update_target_zone(text)

    def _on_camera_index_changed(self, index: int) -> None:
        if self.processor is not None:
            self.processor.update_camera_index(index)

    def _on_source_mode_changed(self, mode: str) -> None:
        if self.processor is not None:
            self.processor.update_source_mode(mode)

    def _on_choose_video_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select video file", "", "Video Files (*.mp4 *.avi *.mkv);;All Files (*)")
        if path:
            if self.processor is not None:
                self.processor.update_video_file(path)


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
