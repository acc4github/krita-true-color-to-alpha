from krita import *
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QCheckBox, QColorDialog, QDialogButtonBox, QMessageBox, QProgressBar
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QColor

from .numpy_bootstrap import ensure_numpy

def color_to_alpha_numpy(img, target, t_thresh, o_thresh):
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

class Worker(QThread):
    finished = pyqtSignal(bytes, int)
    progress = pyqtSignal(int, int)
    cancelled = pyqtSignal(int)

    def __init__(self, img, target, t_th, o_th, job_id):
        super().__init__()
        self.img = img
        self.target = target
        self.t_th = t_th
        self.o_th = o_th
        self.job_id = job_id
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        h = self.img.shape[0]
        strip_h = max(32, h // 20)
        result = np.empty_like(self.img)

        for y in range(0, h, strip_h):
            if self._cancel:
                self.cancelled.emit(self.job_id)
                return
            y2 = min(y + strip_h, h)
            result[y:y2] = color_to_alpha_numpy(
                self.img[y:y2], self.target, self.t_th, self.o_th
            )
            self.progress.emit(int(y2 * 100 / h), self.job_id)

        if self._cancel:
            self.cancelled.emit(self.job_id)
            return

        rgba = np.clip(result * 255.0, 0, 255).astype(np.uint8)
        bgra = rgba[..., [2, 1, 0, 3]].tobytes()
        self.finished.emit(bgra, self.job_id)

class TrueColorToAlphaDialog(QDialog):
    def __init__(self, node, bounds, original_pd):
        super().__init__()
        self.node = node
        self.result_node = None
        self.original_visible = node.visible()
        self.bounds = bounds
        self.original_pd = bytearray(original_pd)
        self.preview_on = True          # default on
        self.target_color = QColor(255, 255, 255)
        self.job_id = 0
        self.current_worker = None
        self.previous_active = None

        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.timeout.connect(self.start_preview_job)

        self.setWindowTitle("True Color to Alpha")
        self.setMinimumWidth(440)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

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

        layout.addWidget(QLabel("Transparency Threshold"))
        t_layout = QHBoxLayout()
        self.trans_slider = self._make_slider(0, 1000, 0)
        self.trans_label = QLabel("0.000")
        self.trans_label.setMinimumWidth(50)
        t_layout.addWidget(self.trans_slider)
        t_layout.addWidget(self.trans_label)
        layout.addLayout(t_layout)

        layout.addWidget(QLabel("Opacity Threshold"))
        o_layout = QHBoxLayout()
        self.opac_slider = self._make_slider(0, 1000, 1000)
        self.opac_label = QLabel("1.000")
        self.opac_label.setMinimumWidth(50)
        o_layout.addWidget(self.opac_slider)
        o_layout.addWidget(self.opac_label)
        layout.addLayout(o_layout)

        self.preview_cb = QCheckBox("Preview")
        self.preview_cb.setChecked(True)          # default on
        self.preview_cb.stateChanged.connect(self.toggle_preview)
        layout.addWidget(self.preview_cb)

        preview_warn = QLabel(
            "Preview creates a temporary layer.\n"
            "Using the preview will leave an add/remove pair in the undo history."
        )
        preview_warn.setStyleSheet("color: #c06000; font-size: 11px;")
        preview_warn.setWordWrap(True)
        layout.addWidget(preview_warn)

        self.keep_original_cb = QCheckBox("Keep original layer")
        self.keep_original_cb.setChecked(False)
        layout.addWidget(self.keep_original_cb)

        warn = QLabel(
            "The result is always written to a new layer to avoid destructive changes.\n"
            "By default the original layer is removed. Tick “Keep original layer” to leave it. (Either way, it will be added to the undo history.)"
        )
        warn.setStyleSheet("color: #c06000; font-size: 11px;")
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

        # Start the first preview immediately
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

    def _cancel_worker(self):
        if self.current_worker and self.current_worker.isRunning():
            self.current_worker.cancel()

    # --- Visibility helpers -------------------------------------------------
    # Quiet: plain setVisible (not recorded in undo). Used for temporary preview.
    # Loud:  toggle_layer_visibility action (recorded in undo). Used only for the final keep-original hide.

    def _quiet_set_visible(self, node, visible):
        """Temporary visibility change. Not recorded in the undo stack."""
        node.setVisible(visible)
        Krita.instance().activeDocument().refreshProjection()

    def _loud_set_visible(self, node, visible, force=False):
        """Visibility change via the UI action so it is recorded in undo.
        force=True temporarily flips the state so the action always fires."""
        if not force and node.visible() == visible:
            return
        doc = Krita.instance().activeDocument()
        if self.previous_active is None:
            self.previous_active = doc.activeNode()
        doc.setActiveNode(node)
        if force and node.visible() == visible:
            node.setVisible(not visible)  # temporary flip so the action records a change
        Krita.instance().action("toggle_layer_visibility").trigger()
        if self.previous_active:
            doc.setActiveNode(self.previous_active)
        doc.refreshProjection()

    def ensure_result_layer(self):
        """Create and add the result layer once. Subsequent calls only ensure it is visible."""
        if self.result_node is None:
            doc = Krita.instance().activeDocument()
            self.result_node = self.node.duplicate()
            self.result_node.setName(self.node.name() + " (Preview)")
            self.node.parentNode().addChildNode(self.result_node, self.node)
        # Always show result and hide original while preview is active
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

    def get_params(self):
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

    def schedule_preview(self):
        if self.preview_on:
            self.debounce.start(25)

    def start_preview_job(self):
        if not self.preview_on:
            return
        self.ensure_result_layer()
        self._cancel_worker()
        self.job_id += 1
        self.progress.setValue(0)

        target, t_th, o_th = self.get_params()
        img = self.pd_to_float(self.original_pd)
        self.current_worker = Worker(img, target, t_th, o_th, self.job_id)
        self.current_worker.progress.connect(self.on_progress)
        self.current_worker.finished.connect(self.on_worker_finished)
        self.current_worker.cancelled.connect(self.on_cancelled)
        self.current_worker.start()

    def on_progress(self, pct, job_id):
        if job_id == self.job_id:
            self.progress.setValue(pct)

    def on_worker_finished(self, result_bytes, job_id):
        if job_id != self.job_id or not self.preview_on or self.result_node is None:
            return
        self.progress.setValue(100)
        self.write_to_node(self.result_node, result_bytes)

    def on_cancelled(self, job_id):
        if job_id == self.job_id:
            self.progress.setValue(0)

    def toggle_preview(self, state):
        self.preview_on = bool(state)
        if self.preview_on:
            self.schedule_preview()
        else:
            self._cancel_worker()
            self.progress.setValue(0)
            self.hide_result_layer()   # only hide, do not remove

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

    def accept(self):
        self._cancel_worker()
        if self.current_worker:
            self.current_worker.wait()

        if self.result_node is None:
            self.ensure_result_layer()

        target, t_th, o_th = self.get_params()
        img = self.pd_to_float(self.original_pd)
        result = color_to_alpha_numpy(img, target, t_th, o_th)

        rgba = np.clip(result * 255.0, 0, 255).astype(np.uint8)
        final_bytes = rgba[..., [2, 1, 0, 3]].tobytes()

        self.result_node.setName(self.node.name() + " (True Color to Alpha)")
        self.write_to_node(self.result_node, final_bytes)

        # Restore original visibility before the final decision
        self._quiet_set_visible(self.node, self.original_visible)

        if not self.keep_original_cb.isChecked():
            parent = self.node.parentNode()
            if parent:
                parent.removeChildNode(self.node)
        else:
            # One undoable hide for the keep-original path
            self._loud_set_visible(self.node, False, force=True)

        self.result_node = None
        super().accept()

    def reject(self):
        self._cancel_worker()
        self.remove_result_layer()   # remove once on cancel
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