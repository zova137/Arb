from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt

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
# Initial state
# ---------------------------------------------------------------------------

class TestPanelInitialState:
    def test_panel_created(self, panel):
        assert panel is not None

    def test_default_structure_aware_config(self, panel):
        cfg = panel.config
        assert isinstance(cfg, StructureAwareConfig)
        assert cfg.ridge_method == RidgeMethod.MEIJERING

    def test_preview_enabled_by_default(self, panel):
        assert panel.btn_preview.isEnabled()

    def test_help_button_exists(self, panel):
        assert panel.btn_help is not None
        assert "Structure-Aware" in panel.btn_help.toolTip()

    def test_buttons_exist(self, panel):
        assert panel.btn_preview is not None
        assert panel.btn_apply_all is not None
        assert panel.btn_reset is not None
        assert panel.btn_open_folder is not None

    def test_progress_hidden(self, panel):
        assert not panel.progress.isVisible()

    def test_open_folder_disabled_initially(self, panel):
        assert not panel.btn_open_folder.isEnabled()

    def test_result_folder_empty(self, panel):
        assert panel.lbl_result_folder.text() == ""


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

class TestPanelSignals:
    def test_preview_signal_emitted(self, panel, qtbot):
        with qtbot.waitSignal(panel.preview_requested, timeout=500):
            panel.btn_preview.click()

    def test_apply_all_signal_emitted(self, panel, qtbot):
        with qtbot.waitSignal(panel.apply_all_requested, timeout=500):
            panel.btn_apply_all.click()

    def test_reset_signal_emitted(self, panel, qtbot):
        with qtbot.waitSignal(panel.reset_requested, timeout=500):
            panel.btn_reset.click()


# ---------------------------------------------------------------------------
# Controls - Structure-Aware specific
# ---------------------------------------------------------------------------

class TestPanelControls:
    def test_ridge_method_combo_exists(self, panel):
        cmb = panel._controls.cmb_ridge_method
        assert cmb.count() == 3  # Meijering, Frangi, Sato

    def test_ridge_method_default_meijering(self, panel):
        cmb = panel._controls.cmb_ridge_method
        assert cmb.currentData() == "meijering"

    def test_denoise_sigma_default(self, panel):
        assert panel._controls.spin_denoise_sigma.value() == 1.0

    def test_tensor_sigma_default(self, panel):
        assert panel._controls.spin_tensor_sigma.value() == 1.0

    def test_coherence_sigma_default(self, panel):
        assert panel._controls.spin_coherence_sigma.value() == 3.0

    def test_score_threshold_default(self, panel):
        assert panel._controls.spin_obs_threshold.value() == 0.1

    def test_obs_min_area_default(self, panel):
        assert panel._controls.spin_obs_min_area.value() == 5

    def test_component_filtering_defaults(self, panel):
        ctrl = panel._controls
        assert ctrl.spin_min_skeleton_length.value() == 10
        assert ctrl.spin_min_elongation.value() == 0.3
        assert ctrl.spin_max_orientation_variation.value() == 60.0
        assert ctrl.spin_min_mean_ridge.value() == 0.05
        assert ctrl.spin_min_mean_coherence.value() == 0.1
        assert ctrl.spin_endpoint_window.value() == 5

    def test_continuity_prediction_defaults(self, panel):
        ctrl = panel._controls
        assert ctrl.spin_max_predicted_gap.value() == 30
        assert ctrl.spin_max_angle_diff.value() == 30.0
        assert ctrl.spin_max_lateral_offset.value() == 10.0
        assert ctrl.spin_max_path_curvature.value() == 45.0
        assert ctrl.spin_min_width_similarity.value() == 0.5
        assert ctrl.spin_min_ridge_gap.value() == 0.05
        assert ctrl.spin_min_connection_conf.value() == 0.7
        assert ctrl.spin_competing_ratio.value() == 1.5
        assert ctrl.chk_one_to_one.isChecked() is True
        assert ctrl.chk_crossing_reject.isChecked() is True
        assert ctrl.chk_predicted_loops.isChecked() is False
        assert ctrl.chk_shortest_path.isChecked() is True

    def test_puncta_detection_defaults(self, panel):
        ctrl = panel._controls
        assert ctrl.spin_puncta_threshold.value() == 3.0
        assert ctrl.spin_puncta_min_area.value() == 2
        assert ctrl.spin_puncta_max_area.value() == 100
        assert ctrl.spin_puncta_min_contrast.value() == 0.05
        assert ctrl.spin_puncta_circularity.value() == 0.7
        assert ctrl.spin_puncta_solidity.value() == 0.8
        assert ctrl.chk_use_circularity.isChecked() is False
        assert ctrl.chk_use_solidity.isChecked() is False

    def test_config_roundtrip(self, panel):
        cfg = StructureAwareConfig(
            denoise_sigma=2.0,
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
        panel.config = cfg
        readback = panel.config
        assert readback.denoise_sigma == 2.0
        assert readback.ridge_method == RidgeMethod.FRANGI
        assert readback.ridge_scales == [1.0, 3.0, 5.0]
        assert abs(readback.ridge_alpha - 0.3) < 1e-6
        assert abs(readback.observed_score_threshold - 0.2) < 1e-6
        assert readback.min_skeleton_length == 20
        assert readback.puncta_threshold == 4.0
        assert readback.use_circularity_filter is True
        assert readback.fill_holes is True

    def test_param_spins_exist(self, panel):
        ctrl = panel._controls
        assert ctrl.spin_denoise_sigma is not None
        assert ctrl.spin_ridge_alpha is not None
        assert ctrl.spin_tensor_sigma is not None
        assert ctrl.spin_coherence_sigma is not None
        assert ctrl.spin_obs_threshold is not None
        assert ctrl.spin_obs_min_area is not None
        assert ctrl.spin_min_skeleton_length is not None
        assert ctrl.spin_max_predicted_gap is not None
        assert ctrl.spin_puncta_threshold is not None

    def test_cleanup_checkboxes_exist(self, panel):
        ctrl = panel._controls
        assert ctrl.chk_fill_holes is not None
        assert ctrl.chk_remove_iso is not None
        assert ctrl.chk_exclude_border is not None
        assert ctrl.spin_min_area is not None
        assert ctrl.spin_morph_open is not None
        assert ctrl.spin_morph_close is not None

    def test_no_compare_all_button(self, panel):
        assert not hasattr(panel, 'btn_compare_all')
        assert not hasattr(panel, 'cmb_method')


# ---------------------------------------------------------------------------
# Previews
# ---------------------------------------------------------------------------

class TestPanelPreviews:
    def test_set_normalized_data(self, panel):
        img = np.random.rand(32, 32).astype(np.float64)
        msk = np.ones((32, 32), dtype=bool)
        panel.set_normalized_data(img, msk)
        assert panel.normalized_image is not None
        assert panel.normalized_mask is not None

    def test_show_preview_stores_normalized(self, panel):
        data = np.random.rand(32, 32).astype(np.float32)
        panel.show_preview(normalized=data, result_data=data, subtitle="score")
        assert panel.normalized_image is not None

    def test_clear_previews_restores_state(self, panel):
        img = np.random.rand(32, 32).astype(np.float64)
        panel.set_normalized_data(img, np.ones((32, 32), dtype=bool))
        panel.clear_previews()
        assert panel.normalized_image is None
        assert panel.normalized_mask is None

    def test_set_qc(self, panel):
        panel._controls.set_qc_text("Pipeline check")
        assert "Pipeline" in panel.lbl_qc.text()

    def test_preview_busy_state(self, panel):
        assert panel.btn_preview.isEnabled()
        panel.set_preview_busy(True)
        assert not panel.btn_preview.isEnabled()
        assert "Running" in panel.btn_preview.text()
        panel.set_preview_busy(False)
        assert panel.btn_preview.isEnabled()

    def test_result_folder_setting(self, panel):
        panel.set_result_folder(r"C:\output\detection")
        assert "detection" in panel.lbl_result_folder.text()

    def test_clear_result_folder(self, panel):
        panel.set_result_folder(r"C:\output")
        panel.clear_result_folder()
        assert panel.lbl_result_folder.text() == ""
        assert not panel.btn_open_folder.isEnabled()


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

class TestPanelProgress:
    def test_show_progress_makes_visible(self, panel):
        panel.show_progress(True)
        assert panel.progress.isVisible()

    def test_set_progress_updates_value(self, panel):
        panel.set_progress(5, 10, "test")
        assert panel.progress.value() == 5

    def test_hide_progress_hides(self, panel):
        panel.show_progress(True)
        panel.hide_progress()
        assert not panel.progress.isVisible()


# ---------------------------------------------------------------------------
# Service access
# ---------------------------------------------------------------------------

class TestPanelService:
    def test_detection_service(self, panel):
        svc = panel.detection_service
        assert svc is not None
        assert panel.thresholding_service is svc

