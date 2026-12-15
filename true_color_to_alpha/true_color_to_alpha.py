from krita import *
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QCheckBox, QColorDialog, QDialogButtonBox, QMessageBox, QProgressBar
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QColor

from .numpy_bootstrap import ensure_numpy


def _is_default_thresholds(t_th, o_th):
    """True when thresholds are at their defaults (0, 1) — the fast path applies."""
    return abs(t_th) < 1e-6 and abs(o_th - 1.0) < 1e-6


def color_to_alpha_numpy(img, target, t_thresh, o_thresh):
    """GIMP-style Color to Alpha (vectorized). img is float32 RGBA in 0–1."""
    src = img[..., :3]
    alpha_in = img[..., 3]
    color = target.reshape(1, 1, 3)
    diff = np.abs(src - color)

    a_cand = np.zeros_like(diff)
    below = diff < (t_thresh + 1e-5)
    above = diff > (o_thresh - 1e-5)
    mid = ~(below | above)
    lower = src < color

    denom_low = np.minimum(o_thresh, color) - t_thresh
    a_low = np.where(denom_low > 1e-5, (diff - t_thresh) / denom_low, 1.0)
    denom_high = np.minimum(o_thresh, 1.0 - color) - t_thresh
    a_high = np.where(denom_high > 1e-5, (diff - t_thresh) / denom_high, 1.0)

    a_cand = np.where(below, 0.0, a_cand)
    a_cand = np.where(above, 1.0, a_cand)
    a_cand = np.where(mid & lower, a_low, a_cand)
    a_cand = np.where(mid & ~lower, a_high, a_cand)

    alpha = np.max(a_cand, axis=2)
    dist = np.max(diff, axis=2)
    ratio = np.where(dist > 1e-5, t_thresh / dist, 0.0)[..., np.newaxis]
    c = color + (src - color) * ratio
    inv_a = np.where(alpha > 1e-5, 1.0 / alpha, 0.0)[..., np.newaxis]
    new_rgb = np.clip(c + (src - c) * inv_a, 0.0, 1.0)
    new_a = alpha_in * alpha
    return np.concatenate([new_rgb, new_a[..., np.newaxis]], axis=2)


def color_to_alpha_numpy_fast_01(img, target):
    """
    Specialized fast path for the common case: transparency threshold = 0,
    opacity threshold = 1. Equivalent result, fewer operations.
    """
    src = img[..., :3]
    alpha_in = img[..., 3]
    color = target.reshape(1, 1, 3)
    diff = np.abs(src - color)

    # Per-channel candidate alpha (thresholds 0/1)
    a_cand = np.zeros_like(diff)
    lower = src < color
    a_cand = np.where(lower, np.where(color > 1e-5, diff / color, 1.0), a_cand)
    a_cand = np.where(~lower, np.where((1.0 - color) > 1e-5, diff / (1.0 - color), 1.0), a_cand)
    # Exact matches stay 0
    a_cand = np.where(diff < 1e-5, 0.0, a_cand)

    alpha = np.max(a_cand, axis=2)
    inv_a = np.where(alpha > 1e-5, 1.0 / alpha, 0.0)[..., np.newaxis]
    new_rgb = np.clip(color + (src - color) * inv_a, 0.0, 1.0)
    new_a = alpha_in * alpha
    return np.concatenate([new_rgb, new_a[..., np.newaxis]], axis=2)


class Worker(QThread):
    """Background worker that processes the image in horizontal strips."""
    finished = pyqtSignal(bytes, int)   # result bytes + job_id
    progress = pyqtSignal(int, int)     # percent + job_id
    cancelled = pyqtSignal(int)         # job_id
    exited = pyqtSignal(int)            # always emitted when the thread ends

    def __init__(self, img, target, t_th, o_th, job_id):
        super().__init__()
        self.img = img
        self.target = target
        self.t_th = t_th
        self.o_th = o_th
        self.job_id = job_id
        self._cancel = False
        self.use_fast = _is_default_thresholds(t_th, o_th)

    def cancel(self):
        """Request stop at the next strip boundary."""
        self._cancel = True

    def run(self):
        try:
            h = self.img.shape[0]
            strip_h = max(32, h // 20)          # adaptive strip height
            result = np.empty_like(self.img)
            process = color_to_alpha_numpy_fast_01 if self.use_fast else color_to_alpha_numpy

            for y in range(0, h, strip_h):
                if self._cancel:
                    self.cancelled.emit(self.job_id)
                    return
                y2 = min(y + strip_h, h)
                if self.use_fast:
                    result[y:y2] = process(self.img[y:y2], self.target)
                else:
                    result[y:y2] = process(
                        self.img[y:y2], self.target, self.t_th, self.o_th
                    )
                self.progress.emit(int(y2 * 100 / h), self.job_id)

            if self._cancel:
                self.cancelled.emit(self.job_id)
                return

            rgba = np.clip(result * 255.0, 0, 255).astype(np.uint8)
            bgra = rgba[..., [2, 1, 0, 3]].tobytes()
            self.finished.emit(bgra, self.job_id)
        finally:
            # Always signal that the thread has fully exited
            self.exited.emit(self.job_id)


class TrueColorToAlphaDialog(QDialog):
    def __init__(self, node, bounds, original_pd):
        super().__init__()
        self.node = node
        self.result_node = None
        self.original_visible = node.visible()
        self.bounds = bounds
        self.original_pd = bytearray(original_pd)
        self.preview_on = True
        self.target_color = QColor(255, 255, 255)
        self.job_id = 0
        self.current_worker = None
        self.pending_job_id = None          # job to start once current worker exits
        self.previous_active = None
        self.last_preview_params = None     # for final reuse on OK

        # Create the float buffer once (reused by every job)
        self.original_float = self.pd_to_float(self.original_pd)

        # Debounce rapid slider moves
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.timeout.connect(self.start_preview_job)

        self.setWindowTitle("True Color to Alpha")
        self.setMinimumWidth(440)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # --- Color picker ---
        color_layout = QHBoxLayout()
        self.color_btn = QPushButton("Pick Color")
        self.color_btn.clicked.connect(self.pick_color)
        self.color_preview = QLabel()
        self.color_preview.setFixedSize(48, 24)
        self._update_color_preview()
        color_layout.addWidget(QLabel("Color:"))
        color_layout.addWidget(self.color_btn)
        color_layout.addWidget(self.color_preview)
        color_layout.addStretch()
        layout.addLayout(color_layout)

        # --- Transparency threshold ---
        layout.addWidget(QLabel("Transparency Threshold"))
        t_layout = QHBoxLayout()
        self.trans_slider = self._make_slider(0, 1000, 0)
        self.trans_label = QLabel("0.000")
        self.trans_label.setMinimumWidth(50)
        t_layout.addWidget(self.trans_slider)
        t_layout.addWidget(self.trans_label)
        layout.addLayout(t_layout)

        # --- Opacity threshold ---
        layout.addWidget(QLabel("Opacity Threshold"))
        o_layout = QHBoxLayout()
        self.opac_slider = self._make_slider(0, 1000, 1000)
        self.opac_label = QLabel("1.000")
        self.opac_label.setMinimumWidth(50)
        o_layout.addWidget(self.opac_slider)
        o_layout.addWidget(self.opac_label)
        layout.addLayout(o_layout)

        # --- Preview checkbox ---
        self.preview_cb = QCheckBox("Preview")
        self.preview_cb.setChecked(True)
        self.preview_cb.stateChanged.connect(self.toggle_preview)
        layout.addWidget(self.preview_cb)

        preview_warn = QLabel(
            "Preview creates a temporary layer.\n"
            "Using the preview will leave an add/remove pair in the undo history."
        )
        preview_warn.setStyleSheet("font-size: 11px;")
        preview_warn.setWordWrap(True)
        layout.addWidget(preview_warn)

        self.keep_original_cb = QCheckBox("Keep original layer")
        self.keep_original_cb.setChecked(False)
        layout.addWidget(self.keep_original_cb)

        warn = QLabel(
            "The result is always written to a new layer to avoid destructive changes.\n"
            "By default the original layer is removed. Tick “Keep original layer” to leave it. (Either way, it will be added to the undo history.)"
        )
        warn.setStyleSheet("font-size: 11px;")
        warn.setWordWrap(True)
        layout.addWidget(warn)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        layout.addWidget(self.progress)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.trans_slider.valueChanged.connect(self.on_slider_change)
        self.opac_slider.valueChanged.connect(self.on_slider_change)

        self.schedule_preview()

    def _make_slider(self, minv, maxv, val):
        s = QSlider(Qt.Horizontal)
        s.setRange(minv, maxv)
        s.setValue(val)
        return s

    def _update_color_preview(self):
        self.color_preview.setStyleSheet(
            f"background-color: {self.target_color.name()}; border: 1px solid #555;"
        )

    def _disconnect_worker(self, worker):
        """Safely disconnect all signals from a worker."""
        if worker is None:
            return
        try:
            worker.progress.disconnect()
            worker.finished.disconnect()
            worker.cancelled.disconnect()
            worker.exited.disconnect()
        except TypeError:
            pass  # already disconnected

    def _stop_worker(self, wait_ms=500):
        """Cancel any running worker and tear it down. Safe to call repeatedly."""
        self.pending_job_id = None
        if self.current_worker and self.current_worker.isRunning():
            self.current_worker.cancel()
            self.current_worker.wait(wait_ms)
        self._disconnect_worker(self.current_worker)
        self.current_worker = None

    def _launch_worker(self, job_id):
        """Create, connect, and start a new Worker for the given job_id."""
        self.progress.setValue(0)
        target, t_th, o_th = self.get_params()
        img = self.original_float                       # reuse the pre-built buffer

        worker = Worker(img, target, t_th, o_th, job_id)
        worker.progress.connect(self.on_progress)
        worker.finished.connect(self.on_worker_finished)
        worker.cancelled.connect(self.on_cancelled)
        worker.exited.connect(self.on_worker_exited)
        self.current_worker = worker
        worker.start()

    def _request_job(self):
        """
        Request a new preview job.
        If a worker is already running, cancel it and remember the new job ID.
        The actual start happens later in on_worker_exited.
        """
        if not self.preview_on:
            return

        self.ensure_result_layer()
        self.job_id += 1
        new_id = self.job_id
        self.pending_job_id = new_id

        if self.current_worker and self.current_worker.isRunning():
            self.current_worker.cancel()
            return  # wait for on_worker_exited

        # Nothing running — start immediately
        self.pending_job_id = None
        self._launch_worker(new_id)

    # --- Preview layer lifecycle -------------------------------------------
    # Visibility helpers below manage the temporary preview layer. "_quiet"
    # changes are NOT recorded in the undo stack; "_loud" changes go through
    # the toggle_layer_visibility action so they ARE recorded.

    def _quiet_set_visible(self, node, visible):
        """Visibility change that is NOT recorded in the undo stack."""
        node.setVisible(visible)
        Krita.instance().activeDocument().refreshProjection()

    def _loud_set_visible(self, node, visible, force=False):
        """Visibility change that IS recorded in the undo stack (via action)."""
        if not force and node.visible() == visible:
            return
        doc = Krita.instance().activeDocument()
        if self.previous_active is None:
            self.previous_active = doc.activeNode()
        doc.setActiveNode(node)
        if force and node.visible() == visible:
            node.setVisible(not visible)
        Krita.instance().action("toggle_layer_visibility").trigger()
        if self.previous_active:
            doc.setActiveNode(self.previous_active)
        doc.refreshProjection()

    def ensure_result_layer(self):
        """Create the preview result layer once and keep it visible."""
        if self.result_node is None:
            self.result_node = self.node.duplicate()
            self.result_node.setName(self.node.name() + " (Preview)")
            self.node.parentNode().addChildNode(self.result_node, self.node)
        self._quiet_set_visible(self.result_node, True)
        self._quiet_set_visible(self.node, False)

    def hide_result_layer(self):
        """Hide the result layer and restore the original (no undo entries)."""
        if self.result_node is None:
            return
        self._quiet_set_visible(self.result_node, False)
        self._quiet_set_visible(self.node, self.original_visible)

    def remove_result_layer(self):
        """Remove the result layer completely (creates one undo entry)."""
        if self.result_node is None:
            return
        parent = self.result_node.parentNode()
        if parent:
            parent.removeChildNode(self.result_node)
        self.result_node = None
        self._quiet_set_visible(self.node, self.original_visible)

    # --- Parameter + pixel-data helpers ------------------------------------

    def get_params(self):
        """Return (target_array, transparency_threshold, opacity_threshold)."""
        c = self.target_color
        target = np.array([c.red(), c.green(), c.blue()], dtype=np.float32) / 255.0
        return target, self.trans_slider.value() / 1000.0, self.opac_slider.value() / 1000.0

    def pd_to_float(self, pd):
        w, h = self.bounds.width(), self.bounds.height()
        arr = np.frombuffer(pd, dtype=np.uint8).reshape(h, w, 4)
        return arr[..., [2, 1, 0, 3]].astype(np.float32) / 255.0

    def write_to_node(self, node, pd_bytes):
        node.setPixelData(
            pd_bytes,
            self.bounds.x(), self.bounds.y(),
            self.bounds.width(), self.bounds.height()
        )
        Krita.instance().activeDocument().refreshProjection()

    # --- Preview job scheduling and callbacks ------------------------------

    def schedule_preview(self):
        if self.preview_on:
            self.debounce.start(25)

    def start_preview_job(self):
        self._request_job()

    def on_progress(self, pct, job_id):
        if job_id == self.job_id:
            self.progress.setValue(pct)

    def on_worker_finished(self, result_bytes, job_id):
        if job_id != self.job_id or not self.preview_on or self.result_node is None:
            return
        self.progress.setValue(100)
        self.write_to_node(self.result_node, result_bytes)
        # Remember the parameters that produced this preview
        target, t, o = self.get_params()
        self.last_preview_params = (tuple(target), t, o)

    def on_cancelled(self, job_id):
        if job_id == self.job_id:
            self.progress.setValue(0)

    def on_worker_exited(self, job_id):
        """Called only after a worker has fully exited. Starts any pending newer job."""
        if self.current_worker and self.current_worker.job_id == job_id:
            self._disconnect_worker(self.current_worker)
            self.current_worker = None

        if self.pending_job_id is not None and self.pending_job_id != job_id:
            next_id = self.pending_job_id
            self.pending_job_id = None
            if self.preview_on:
                self._launch_worker(next_id)

    def toggle_preview(self, state):
        self.preview_on = bool(state)
        if self.preview_on:
            self.schedule_preview()
        else:
            self.pending_job_id = None
            if self.current_worker and self.current_worker.isRunning():
                self.current_worker.cancel()
            self.progress.setValue(0)
            self.hide_result_layer()

    def on_slider_change(self, _value):
        self.trans_label.setText(f"{self.trans_slider.value()/1000.0:.3f}")
        self.opac_label.setText(f"{self.opac_slider.value()/1000.0:.3f}")
        self.schedule_preview()

    def pick_color(self):
        c = QColorDialog.getColor(self.target_color, self, "Target Color")
        if c.isValid():
            self.target_color = c
            self._update_color_preview()
            self.schedule_preview()

    # --- Finalization ------------------------------------------------------

    def _finalize_result(self, target, t_th, o_th):
        """
        Ensure self.result_node holds the final pixels for the given params.
        Reuses the preview result when the parameters match; otherwise computes
        synchronously using the appropriate kernel.
        """
        current = (tuple(target), t_th, o_th)
        if self.result_node is not None and self.last_preview_params == current:
            return  # preview already matches

        if self.result_node is None:
            self.ensure_result_layer()

        if _is_default_thresholds(t_th, o_th):
            result = color_to_alpha_numpy_fast_01(self.original_float, target)
        else:
            result = color_to_alpha_numpy(self.original_float, target, t_th, o_th)

        rgba = np.clip(result * 255.0, 0, 255).astype(np.uint8)
        final_bytes = rgba[..., [2, 1, 0, 3]].tobytes()
        self.write_to_node(self.result_node, final_bytes)

    def closeEvent(self, event):
        """Cleanup when the dialog is closed with the window X button."""
        self._stop_worker(500)
        self.remove_result_layer()
        super().closeEvent(event)

    def accept(self):
        self._stop_worker(1000)

        target, t_th, o_th = self.get_params()
        self._finalize_result(target, t_th, o_th)
        self.result_node.setName(self.node.name() + " (True Color to Alpha)")
        self._quiet_set_visible(self.node, self.original_visible)

        if not self.keep_original_cb.isChecked():
            parent = self.node.parentNode()
            if parent:
                parent.removeChildNode(self.node)
        else:
            self._loud_set_visible(self.node, False, force=True)

        self.result_node = None
        super().accept()

    def reject(self):
        self._stop_worker(500)
        self.remove_result_layer()
        super().reject()


class TrueColorToAlphaExtension(Extension):
    def __init__(self, parent):
        super().__init__(parent)

    def setup(self):
        pass

    def createActions(self, window):
        action = window.createAction("true_color_to_alpha", "True Color to Alpha", "tools/scripts")
        action.triggered.connect(self.run)

    def run(self):
        global np
        np = ensure_numpy()
        if np is None:
            return

        doc = Krita.instance().activeDocument()
        if not doc:
            return
        node = doc.activeNode()
        if not node or node.type() != "paintlayer":
            QMessageBox.information(None, "True Color to Alpha", "Select a paint layer.")
            return
        if node.colorModel() != "RGBA" or node.colorDepth() != "U8":
            QMessageBox.information(None, "True Color to Alpha",
                "This plugin currently supports 8-bit RGBA layers only.")
            return

        bounds = node.bounds()
        if bounds.isEmpty():
            return
        original = node.pixelData(bounds.x(), bounds.y(), bounds.width(), bounds.height())
        if not original:
            return

        dlg = TrueColorToAlphaDialog(node, bounds, original)
        dlg.exec_()


Krita.instance().addExtension(TrueColorToAlphaExtension(Krita.instance()))