import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from auv_control_lowlevel.allocation import allocate, body_up, build_matrix


@pytest.fixture
def actuation():
    repo = Path(__file__).resolve().parents[4]
    default = repo / 'contracts' / 'hydrodynamics_params.yaml'
    with Path(os.environ.get('AUV_CONTRACT_PATH', default)).open() as contract:
        return yaml.safe_load(contract)['actuation']


@pytest.mark.parametrize('axis', range(6))
@pytest.mark.parametrize('sign', [-1, 1])
def test_independent_axis(actuation, axis, sign):
    matrix = build_matrix(actuation)
    wrench = np.eye(6)[axis] * sign
    thrust = allocate(matrix, np.linalg.pinv(matrix), wrench, 40.0)
    np.testing.assert_allclose(matrix @ thrust, wrench, atol=1e-10)


def test_channel_order(actuation):
    actuation['thrusters'].reverse()
    matrix = build_matrix(actuation)
    np.testing.assert_allclose(matrix[:3, 0], [2**-0.5, 2**-0.5, 0])
    np.testing.assert_allclose(matrix[:3, 4:], np.tile([[0], [0], [1]], (1, 4)))
    np.testing.assert_allclose(matrix[3:, 4], [-0.218, -0.120, 0.0])


def test_unreachable_wrench_uses_available_heave(actuation):
    matrix = build_matrix(actuation)
    thrust = allocate(matrix, np.linalg.pinv(matrix), [0, 0, 200, 0, 0, 0], 40.0)
    assert np.max(np.abs(thrust)) <= 40.0
    np.testing.assert_allclose(matrix @ thrust, [0, 0, 160, 0, 0, 0], atol=1e-10)


def test_zero_wrench(actuation):
    matrix = build_matrix(actuation)
    np.testing.assert_array_equal(
        allocate(matrix, np.linalg.pinv(matrix), np.zeros(6), 40.0), np.zeros(8)
    )


def test_positive_roll_requires_negative_torque():
    quaternion = SimpleNamespace(x=np.sin(0.1), y=0.0, z=0.0, w=np.cos(0.1))
    np.testing.assert_allclose(body_up(quaternion), [0, np.sin(0.2), np.cos(0.2)])
    # The body gravity alignment error is body Z crossed with world Z.
    assert np.cross([0, 0, 1], body_up(quaternion))[0] < 0
