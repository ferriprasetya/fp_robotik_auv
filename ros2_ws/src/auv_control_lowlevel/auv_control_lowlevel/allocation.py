"""BlueROV2 Heavy thrust allocation in base_link (FLU)."""
import numpy as np
from scipy.optimize import lsq_linear


def build_matrix(actuation):
    thrusters = sorted(actuation['thrusters'], key=lambda thruster: thruster['id'])
    if actuation['num_thrusters'] != 8 or [t['id'] for t in thrusters] != list(range(1, 9)):
        raise ValueError('Expected thruster IDs 1 through 8')
    positions = np.array([t['position'] for t in thrusters], dtype=float)
    directions = np.array([t['direction'] for t in thrusters], dtype=float)
    norms = np.linalg.norm(directions, axis=1)
    if not np.isfinite(positions).all() or not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError('Invalid thruster geometry')
    directions /= norms[:, None]
    matrix = np.vstack((directions.T, np.cross(positions, directions).T))
    if np.linalg.matrix_rank(matrix) != 6:
        raise ValueError('Thruster geometry cannot control all six axes')
    return matrix


def allocate(matrix, pseudoinverse, wrench, limit):
    thrust = pseudoinverse @ wrench
    if np.max(np.abs(thrust)) <= limit:
        return thrust
    # Normalize residuals by the available authority of each axis.
    authority = limit * np.sum(np.abs(matrix), axis=1)
    result = lsq_linear(matrix / authority[:, None], wrench / authority,
                        bounds=(-limit, limit), method='bvls')
    if not result.success:
        raise RuntimeError('Bounded thrust allocation failed')
    return result.x


def body_up(quaternion):
    """World up expressed in the body frame, or None for an invalid quaternion."""
    vector = np.array([quaternion.x, quaternion.y, quaternion.z, quaternion.w])
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    x, y, z, w = vector / norm
    return np.array([2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)])
