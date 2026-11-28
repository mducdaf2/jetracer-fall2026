"""Thin camera wrapper around jetcam (CSI/USB) or OpenCV (webcam/test file)."""
import importlib

import cv2


class Camera(object):
    """Unified ``read() -> BGR numpy frame`` interface.

    kind:
      'csi' - jetcam.csi_camera.CSICamera (Jetson Nano CSI camera)
      'usb' - jetcam.usb_camera.USBCamera
      'cv2' - cv2.VideoCapture(index), useful for a USB webcam or a PC test
    """

    def __init__(self, kind="csi", width=224, height=224, fps=30, index=0):
        self.kind = kind
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.index = int(index)
        self._jetcam = None
        self._capture = None

        if kind in ("csi", "usb"):
            module_name = "jetcam.csi_camera" if kind == "csi" else "jetcam.usb_camera"
            class_name = "CSICamera" if kind == "csi" else "USBCamera"
            camera_class = getattr(importlib.import_module(module_name), class_name)
            try:
                self._jetcam = camera_class(width=self.width, height=self.height,
                                            capture_fps=self.fps)
            except TypeError:  # older jetcam without capture_fps on USBCamera
                self._jetcam = camera_class(width=self.width, height=self.height)
            self._jetcam.running = True
        elif kind == "cv2":
            self._capture = cv2.VideoCapture(self.index)
            if not self._capture.isOpened():
                raise RuntimeError("cannot open cv2 camera index %d" % self.index)
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        else:
            raise ValueError("unknown camera kind: %s" % kind)

    def read(self):
        """Return the latest BGR frame, or None if unavailable."""
        if self._jetcam is not None:
            frame = self._jetcam.value
            if frame is None and hasattr(self._jetcam, "read"):
                try:
                    frame = self._jetcam.read()
                except Exception:
                    frame = None
            return frame
        ok, frame = self._capture.read()
        return frame if ok else None

    def release(self):
        if self._jetcam is not None:
            try:
                self._jetcam.running = False
            except Exception:
                pass
        if self._capture is not None:
            self._capture.release()

    def describe(self):
        return "%s %dx%d @%dfps" % (self.kind, self.width, self.height, self.fps)
