from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from arb.models.processing import RidgeMethod, StructureAwareConfig
from arb.widgets.axon_thresholding_panel import AxonThresholdingPanel
from arb.widgets.threshold_controls_panel import ThresholdControlsPanel


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def panel(qtbot) -> AxonThresholdingPanel:
    p = AxonThresholdingPanel()
    qtbot.addWidget(p)
    p.show()
    return p


@pytest.fixture
def controls(qtbot) -> ThresholdControlsPanel:
    c = ThresholdControlsPanel()
    qtbot.addWidget(c)
    c.show()
    return c


# ---------------------------------------------------------------------------
# ThresholdControlsPanel tests
# ---------------------------------------------------------------------------


class TestThresholdControlsPanel:
    def test_initial_ridge_method(self, controls):
        assert controls.cmb_ridge_method.currentData() == "meijering"

    def test_initial_denoise_sigma(self, controls):
        assert controls.spin_denoise_sigma.value() == 1.0

    def test_initial_tensor_sigma(self, controls):
        assert controls.spin_tensor_sigma.value() == 1.0

    def test_initial_coherence_sigma(self, controls):
        assert controls.spin_coherence_sigma.value() == 3.0

    def test_initial_score_threshold(self, controls):
        assert controls.spin_obs_threshold.value() == 0.1

    def test_initial_scales(self, controls):
        assert controls._parse_scales() == [1.0, 2.0, 3.0, 4.0]

    def test_config_roundtrip(self, controls):
        cfg = StructureAwareConfig(
            denoise_sigma=2.5,
            ridge_method=RidgeMethod.FRANGI,
            ridge_scales=[1.0, 3.0, 5.0],
            ridge_alpha=0.3,
            tensor_sigma=1.5,
            coherence_sigma=4.0,
            observed_score_threshold=0.2,
            observed_min_area=10,
            min_skeleton_length=20,
            min_elongation=0.5,
            max_orientation_variation=45.0,
            min_mean_ridge_response=0.1,
            min_mean_coherence=0.2,
            endpoint_direction_window=7,
            max_predicted_gap=50,
            max_angle_difference=20.0,
            max_lateral_offset=8.0,
            max_path_curvature=30.0,
            min_width_similarity=0.6,
            min_ridge_evidence_in_gap=0.1,
            min_connection_confidence=0.8,
            competing_candidate_ratio=2.0,
            one_to_one_matching=False,
            crossing_bridge_rejection=False,
            predicted_loops=True,
            local_shortest_path_refinement=False,
            puncta_threshold=4.0,
            puncta_min_area=3,
            puncta_max_area=50,
            puncta_min_contrast=0.1,
            puncta_circularity_min=0.8,
            puncta_solidity_min=0.9,
            use_circularity_filter=True,
            use_solidity_filter=True,
            min_object_area=20,
            fill_holes=True,
            remove_isolated_pixels=False,
            morph_opening=2,
            morph_closing=1,
            exclude_border_objects=True,
        )
        controls.config = cfg
        readback = controls.config
        assert readback.denoise_sigma == 2.5
        assert readback.ridge_method == RidgeMethod.FRANGI
        assert readback.ridge_scales == [1.0, 3.0, 5.0]
        assert abs(readback.ridge_alpha - 0.3) < 1e-6
        assert readback.tensor_sigma == 1.5
        assert readback.coherence_sigma == 4.0
        assert abs(readback.observed_score_threshold - 0.2) < 1e-6
        assert readback.observed_min_area == 10
        assert readback.min_skeleton_length == 20
        assert readback.puncta_threshold == 4.0
        assert readback.use_circularity_filter is True
        assert readback.fill_holes is True

    def test_param_changed_signal_emitted(self, controls, qtbot):
        received = []

        def on_change():
            received.append(1)

        controls.param_changed.connect(on_change)
        controls.spin_denoise_sigma.setValue(3.0)
        assert len(received) >= 1

    def test_preview_signal(self, controls, qtbot):
        received = []

        def on_preview():
            received.append(1)

        with qtbot.waitSignal(controls.preview_requested, timeout=500):
            controls.preview_requested.connect(on_preview)
            controls.btn_preview.click()

    def test_apply_all_signal(self, controls, qtbot):
        received = []

        def on_apply():
            received.append(1)

        with qtbot.waitSignal(controls.apply_all_requested, timeout=500):
            controls.apply_all_requested.connect(on_apply)
            controls.btn_apply_all.click()

    def test_reset_emits_signal(self, controls, qtbot):
        received = []

        def on_reset():
            received.append(1)

        with qtbot.waitSignal(controls.reset_requested, timeout=500):
            controls.reset_requested.connect(on_reset)
            controls.btn_reset.click()

    def test_step_signal(self, controls, qtbot):
        """Step preview signal is emitted."""
        from arb.models.stages import WorkflowStep
        with qtbot.waitSignal(controls.step_preview_requested, timeout=500):
            w = controls._step_widgets[WorkflowStep.CONNECT]
            w._btn_preview.click()

    def test_step_navigator_exists(self, controls):
        """Step navigator widget exists."""
        assert hasattr(controls, '_step_navigator')
        assert controls._step_navigator is not None

    def test_step_status_tracking(self, controls):
        """Step statuses default to NOT_READY."""
        from arb.models.stages import StepStatus, WorkflowStep
        for step in WorkflowStep:
            assert controls._step_statuses[step] == StepStatus.NOT_READY

    def test_advanced_section_collapsed_by_default(self, controls):
        from arb.models.stages import WorkflowStep
        page = controls._step_widgets[WorkflowStep.DETECT]
        # ParameterSection creates a CollapsibleGroupBox collapsed by default
        # Check for the advanced warning label
        from PySide6.QtWidgets import QLabel
        labels = [c for c in page.findChildren(QLabel)
                  if "safe to leave at defaults" in c.text()]
        assert len(labels) >= 1

    def test_help_button_emits(self, controls, qtbot):
        with qtbot.waitSignal(controls.help_requested, timeout=500):
            controls.btn_help.click()

    def test_parse_scales_comma(self, controls):
        controls.edit_ridge_scales.setText("0.5, 1, 2, 4")
        assert controls._parse_scales() == [0.5, 1.0, 2.0, 4.0]

    def test_parse_scales_semicolon(self, controls):
        controls.edit_ridge_scales.setText("1;2;3")
        assert controls._parse_scales() == [1.0, 2.0, 3.0]

    def test_parse_scales_invalid_fallback(self, controls):
        controls.edit_ridge_scales.setText("abc")
        assert controls._parse_scales() == [1.0, 2.0, 3.0, 4.0]

    def test_set_qc_text(self, controls):
        controls.set_qc_text("Ridge: meijering  |  Coherence: 0.85")
        assert "Ridge" in controls.lbl_qc.text()

    def test_set_warnings(self, controls):
        controls.set_warnings(["Low signal", "High coverage"])
        assert controls.lbl_warnings.isVisible()
        assert "Low signal" in controls.lbl_warnings.text()
        controls.set_warnings([])
        assert not controls.lbl_warnings.isVisible()


# ---------------------------------------------------------------------------
# AxonThresholdingPanel tests
# ---------------------------------------------------------------------------


class TestAxonThresholdingPanel:
    def test_initial_config_type(self, panel):
        cfg = panel.config
        assert isinstance(cfg, StructureAwareConfig)

    def test_detection_service_accessible(self, panel):
        svc = panel.detection_service
        assert svc is not None
        # Should also be accessible via legacy alias
        assert panel.thresholding_service is svc

    def test_config_roundtrip(self, panel):
        cfg = StructureAwareConfig(denoise_sigma=3.0, ridge_method=RidgeMethod.SATO)
        panel.config = cfg
        assert panel.config.denoise_sigma == 3.0
        assert panel.config.ridge_method == RidgeMethod.SATO

    def test_set_result_folder(self, panel):
        panel.set_result_folder(r"C:\output\detection")
        assert "detection" in panel.lbl_result_folder.text()
        assert panel.btn_open_folder.isEnabled()

    def test_clear_result_folder(self, panel):
        panel.set_result_folder(r"C:\output")
        panel.clear_result_folder()
        assert panel.lbl_result_folder.text() == ""
        assert not panel.btn_open_folder.isEnabled()

    def test_show_preview_updates_histogram(self, panel):
        data = np.random.rand(32, 32).astype(np.float32)
        panel.show_preview(normalized=data, result_data=data, subtitle="score")
        assert panel.normalized_image is not None

    def test_set_normalized_data(self, panel):
        img = np.random.rand(32, 32).astype(np.float64)
        msk = np.ones((32, 32), dtype=bool)
        panel.set_normalized_data(img, msk)
        assert panel.normalized_image is not None
        assert panel.normalized_mask is not None

    def test_clear_previews(self, panel):
        img = np.random.rand(32, 32).astype(np.float64)
        panel.set_normalized_data(img, np.ones((32, 32), dtype=bool))
        panel.clear_previews()
        assert panel.normalized_image is None
        assert panel.normalized_mask is None

    def test_progress_controls(self, panel):
        panel.show_progress(True)
        assert panel.progress.isVisible()
        panel.hide_progress()
        assert not panel.progress.isVisible()

    def test_set_progress(self, panel):
        panel.set_progress(5, 10, "testing")
        assert panel.progress.isVisible()
        assert panel.progress.value() == 5

    def test_preview_busy(self, panel):
        assert panel.btn_preview.isEnabled()
        panel.set_preview_busy(True)
        assert not panel.btn_preview.isEnabled()
        assert "Running" in panel.btn_preview.text()
        panel.set_preview_busy(False)
        assert panel.btn_preview.isEnabled()

    def test_preview_requested_signal(self, panel, qtbot):
        with qtbot.waitSignal(panel.preview_requested, timeout=500):
            panel.btn_preview.click()

    def test_apply_all_requested_signal(self, panel, qtbot):
        with qtbot.waitSignal(panel.apply_all_requested, timeout=500):
            panel.btn_apply_all.click()

    def test_reset_requested_signal(self, panel, qtbot):
        with qtbot.waitSignal(panel.reset_requested, timeout=500):
            panel.btn_reset.click()

    def test_property_compat_refs(self, panel):
        """Verify key widget references exist."""
        assert panel.lbl_qc is not None
        assert panel.btn_help is not None
        assert panel.btn_preview is not None
        assert panel.btn_apply_all is not None
        assert panel.btn_reset is not None
        assert panel.lbl_result_folder is not None
        assert panel.btn_open_folder is not None
        assert panel.progress is not None

    def test_no_compare_all_button(self, panel):
        """Compare All button should not exist in structure-aware panel."""
        assert not hasattr(panel, 'btn_compare_all')
        assert not hasattr(panel, 'cmb_method')
