"""Tests for DAVE-ported offshore current, turbulence, and wave orbital physics."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / 'scripts'))

from dave_offshore_current import (  # noqa: E402
    DaveOffshoreCurrentModel,
    GaussMarkovProcess,
    OffshoreWaveOrbitalModel,
    StratifiedCurrentTable,
)


def test_gauss_markov_stays_within_bounds_and_is_reproducible() -> None:
    gm1 = GaussMarkovProcess(mean=0.0, min_val=-0.2, max_val=0.2, mu=0.15, noise_amp=0.1, seed=7)
    gm2 = GaussMarkovProcess(mean=0.0, min_val=-0.2, max_val=0.2, mu=0.15, noise_amp=0.1, seed=7)
    vals1 = [gm1.update(i * 0.1) for i in range(1, 100)]
    vals2 = [gm2.update(i * 0.1) for i in range(1, 100)]
    assert vals1 == vals2
    assert all(-0.2 <= v <= 0.2 for v in vals1)
    assert any(abs(v) > 1e-4 for v in vals1)


def test_stratified_current_decays_with_depth() -> None:
    table = StratifiedCurrentTable()
    s_surface = table.scale_at_depth(0.0)
    s_mid = table.scale_at_depth(-3.65)
    s_seabed = table.scale_at_depth(-7.85)
    assert s_surface > s_mid > s_seabed > 0.0
    assert s_mid == pytest.approx(1.0, abs=1e-6)


def test_wave_orbital_velocity_decays_exponentially_with_depth() -> None:
    waves = OffshoreWaveOrbitalModel(amplitude_m=0.4, period_s=6.0, direction_deg=90.0)
    shallow_mags = [
        math.sqrt(sum(c * c for c in waves.velocity(t * 0.2, -0.5)))
        for t in range(40)
    ]
    deep_mags = [
        math.sqrt(sum(c * c for c in waves.velocity(t * 0.2, -7.5)))
        for t in range(40)
    ]
    assert max(shallow_mags) > max(deep_mags)
    # Non-zero vertical (heave) wave orbital component
    assert any(abs(waves.velocity(t * 0.2, -1.5)[2]) > 0.05 for t in range(40))


def test_dave_offshore_model_produces_3d_reproducible_flow() -> None:
    m1 = DaveOffshoreCurrentModel(scenario='E3', seed=42)
    m2 = DaveOffshoreCurrentModel(scenario='E3', seed=42)
    seq1 = [m1.vector(t * 0.1, depth_z_enu=-2.5) for t in range(100)]
    seq2 = [m2.vector(t * 0.1, depth_z_enu=-2.5) for t in range(100)]
    assert seq1 == seq2
    assert any(abs(v[2]) > 0.01 for v in seq1)
    assert all(all(math.isfinite(c) for c in v) for v in seq1)


@pytest.mark.parametrize(
    'preset_name',
    ['java_sea_transition', 'java_sea_west_monsoon', 'java_sea_east_monsoon'],
)
def test_java_sea_copernicus_presets_replay_cleanly(preset_name: str) -> None:
    m1 = DaveOffshoreCurrentModel(java_sea_preset=preset_name, seed=42)
    m2 = DaveOffshoreCurrentModel(java_sea_preset=preset_name, seed=42)
    seq1 = [m1.vector(t * 0.1, depth_z_enu=-3.65) for t in range(50)]
    seq2 = [m2.vector(t * 0.1, depth_z_enu=-3.65) for t in range(50)]
    assert seq1 == seq2
    assert any(abs(v[2]) > 0.01 for v in seq1)
    rho = m1.density_at_depth(-3.65)
    assert 1015.0 <= rho <= 1025.0


def test_trochoid_wave_elevation_and_gradient_undulate() -> None:
    waves = OffshoreWaveOrbitalModel(amplitude_m=0.55, period_s=5.5, direction_deg=317.3)
    etas = [waves.elevation(3.0, 0.0, t * 0.25) for t in range(40)]
    grads = [waves.surface_gradient(3.0, 0.0, t * 0.25) for t in range(40)]
    assert max(etas) > 0.2
    assert min(etas) < -0.2
    assert any(abs(gx) > 0.02 or abs(gy) > 0.02 for gx, gy in grads)


def test_camera_preview_gui_config_is_valid_and_top_right() -> None:
    import xml.etree.ElementTree as ET

    gui_cfg = PACKAGE / 'config' / 'camera_preview_gui.config'
    assert gui_cfg.is_file()
    wrapped = f'<root>{gui_cfg.read_text(encoding="utf-8").replace("<?xml version=\"1.0\"?>", "")}</root>'
    root = ET.fromstring(wrapped)
    img_plugin = root.find(".//plugin[@filename='ImageDisplay']")
    assert img_plugin is not None
    assert img_plugin.findtext('topic') == '/bluerov2/camera/image'
    anchors = [(el.attrib.get('own'), el.attrib.get('target')) for el in img_plugin.findall('.//anchors/line')]
    assert ('right', 'right') in anchors
    assert ('top', 'top') in anchors
