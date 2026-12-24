import torch
from rotation_utils import rotation_matrix, transport

def init_ring0(device=None, dtype=torch.float64):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Use the same device and dtype for all tensors.
    def v(x, y, z):
        return torch.tensor([x, y, z], device=device, dtype=dtype)

    def s(x):
        return torch.tensor(x, device=device, dtype=dtype)

    # XYZ coordinates of the 16 ring joints on each face.
    block_u = torch.zeros((16,3), device=device, dtype=dtype)
    block_d = torch.zeros((16,3), device=device, dtype=dtype)

    # A2 ring joints
    block_u[0] = v(1119.3490, 222.6524, 750.0)
    block_u[1] = v(0.0, 0.0, 750.0)
    block_u[2] = v(-1119.3490, 222.6524, 750.0)

    # Ring 0 has zero joint errors.
    error_vectors = {
        'l1': torch.zeros(3, device=device, dtype=dtype),
        'l2': torch.zeros(3, device=device, dtype=dtype),
        'r1': torch.zeros(3, device=device, dtype=dtype),
        'r2': torch.zeros(3, device=device, dtype=dtype),
        'l3': torch.zeros(3, device=device, dtype=dtype),
    }

    # Apply the sign convention for each longitudinal joint.
    error_vectors['l1'][:2] *= -1
    error_vectors['l2'][:2] *= -1
    error_vectors['r1'][1] *= -1
    error_vectors['r2'][1] *= -1
    error_vectors['l3'][:2] *= -1

    # Positive angles rotate counterclockwise about Z.
    z0 = s(0.0)
    degrees = {
        'l1': torch.stack([z0, z0, torch.deg2rad(s(-33.75))]),
        'l2': torch.stack([z0, z0, torch.deg2rad(s(-101.25))]),
        'l3': torch.stack([z0, z0, torch.deg2rad(s(-171.25))]),
        'r1': torch.stack([z0, z0, torch.deg2rad(s(33.75))]),
        'r2': torch.stack([z0, z0, torch.deg2rad(s(101.25))]),
        'r3': torch.stack([z0, z0, torch.deg2rad(s(171.25))]),
    }

    # Joint rotations
    e0 = s(0.0)
    revolve_matrices = {
        'l1': rotation_matrix(e0),
        'l2': rotation_matrix(e0),
        'r1': rotation_matrix(-e0),
        'r2': rotation_matrix(-e0),
        'l3': rotation_matrix(e0),
    }

    # Transform joint errors into global coordinates.
    global_errors = {
        'l1': transport(error_vectors['l1'], degrees['l1']),
        'l2': revolve_matrices['l1'] @ transport(error_vectors['l2'], degrees['l2']),
        'r1': transport(error_vectors['r1'], degrees['r1']),
        'r2': revolve_matrices['r1'] @ transport(error_vectors['r2'], degrees['r2']),
        'l3': revolve_matrices['l2'] @ transport(error_vectors['l3'], degrees['l3']),
    }

    # Nominal feature vectors (mm)
    standards = {
        'l0': v(-1625.0429, 492.9514, 0.0),

        # A1
        'l1_4': v(-443.2444, 363.7613, 750.0),
        'l1_5': v(-1077.3047, 1312.6996, 750.0),
        'l1_6': v(-1299.9571, 2432.0486, 750.0),
        'l1': v(-1243.7540, 3002.6878, 0.0),

        # B1
        'l2_7': v(166.4441, 548.7035, 750.0),
        'l2_8': v(800.5044, 1497.6418, 750.0),
        'l2_9': v(1749.4427, 2131.7021, 750.0),
        'l2': v(2323.2141, 2303.0282, 0.0),

        'l2_u': v(2285.0288, 2295.5150, 450.0),  # 450
        'l2_d': v(2373.5320, 2312.1264, -450.0),  # -450

        'r0': v(1625.0429, 492.9514, 0.0),

        # A3
        'r1_16': v(443.2444, 363.7613, 750.0),
        'r1_15': v(1077.3047, 1312.6996, 750.0),
        'r1_14': v(1299.9571, 2432.0486, 750.0),
        'r1': v(1243.7540, 3002.6878, 0.0),

        # B2
        'r2_13': v(-166.4441, 548.7035, 750.0),
        'r2_12': v(-800.5044, 1497.6418, 750.0),
        'r2_11': v(-1749.4427, 2131.7021, 750.0),
        'r2': v(-2323.2141, 2303.0282, 0.0),
        'r2_u': v(-2285.0288, 2295.5150, 450.0),  # 450
        'r2_d': v(-2373.5320, 2312.1264, -450.0),  # -450

        # K vectors from the upper left joint
        'k_ru': v(1167.5362, 0.0, 0.0),  # 0
        'k_rd': v(1079.0330, 16.6114, -900.0),  # -900
        'k_ld': v(88.5032, 16.6114, -900.0),  # -900
        'klh': v(583.7681, 58.8458, 300.0),  # To the ring hole (delta Z = +300 mm)
    }

    # Rotate the nominal vectors.
    rotated = {
        'l0': standards['l0'],

        'l1':   revolve_matrices['l1'] @ standards['l1'],
        'l1_4': revolve_matrices['l1'] @ standards['l1_4'],
        'l1_5': revolve_matrices['l1'] @ standards['l1_5'],
        'l1_6': revolve_matrices['l1'] @ standards['l1_6'],

        'l2':   revolve_matrices['l2'] @ (revolve_matrices['l1'] @ standards['l2']),
        'l2_7': revolve_matrices['l2'] @ (revolve_matrices['l1'] @ standards['l2_7']),
        'l2_8': revolve_matrices['l2'] @ (revolve_matrices['l1'] @ standards['l2_8']),
        'l2_9': revolve_matrices['l2'] @ (revolve_matrices['l1'] @ standards['l2_9']),
        'l2_u':  revolve_matrices['l2'] @ (revolve_matrices['l1'] @ standards['l2_u']),
        'l2_d':  revolve_matrices['l2'] @ (revolve_matrices['l1'] @ standards['l2_d']),

        'r0': standards['r0'],

        'r1':    revolve_matrices['r1'] @ standards['r1'],
        'r1_16': revolve_matrices['r1'] @ standards['r1_16'],
        'r1_15': revolve_matrices['r1'] @ standards['r1_15'],
        'r1_14': revolve_matrices['r1'] @ standards['r1_14'],

        'r2':    revolve_matrices['r2'] @ (revolve_matrices['r1'] @ standards['r2']),
        'r2_13': revolve_matrices['r2'] @ (revolve_matrices['r1'] @ standards['r2_13']),
        'r2_12': revolve_matrices['r2'] @ (revolve_matrices['r1'] @ standards['r2_12']),
        'r2_11': revolve_matrices['r2'] @ (revolve_matrices['r1'] @ standards['r2_11']),
        'r2_u': revolve_matrices['r2'] @ (revolve_matrices['r1'] @ standards['r2_u']),
        'r2_d': revolve_matrices['r2'] @ (revolve_matrices['r1'] @ standards['r2_d']),

        'klh':  revolve_matrices['l3']@(revolve_matrices['l2'] @ (revolve_matrices['l1'] @ standards['klh'])),
        'k_ld':  revolve_matrices['l3']@(revolve_matrices['l2'] @ (revolve_matrices['l1'] @ standards['k_ld'])),
        'k_ru':  revolve_matrices['l3']@(revolve_matrices['l2'] @ (revolve_matrices['l1'] @ standards['k_ru'])),
        'k_rd':  revolve_matrices['l3']@(revolve_matrices['l2'] @ (revolve_matrices['l1'] @ standards['k_rd'])),
    }

    # Accumulate vectors and joint errors in the global frame.
    sum_points = {

        'l1_4': rotated['l0'] + global_errors['l1'] + rotated['l1_4'],
        'l1_5': rotated['l0'] + global_errors['l1'] + rotated['l1_5'],
        'l1_6': rotated['l0'] + global_errors['l1'] + rotated['l1_6'],

        'l2_mid': rotated['l0'] + global_errors['l1'] + rotated['l1'] + global_errors['l2'] + rotated['l2'],
        'l2_7': rotated['l0'] + global_errors['l1'] + rotated['l1'] + global_errors['l2'] + rotated['l2_7'],
        'l2_8': rotated['l0'] + global_errors['l1'] + rotated['l1'] + global_errors['l2'] + rotated['l2_8'],
        'l2_9': rotated['l0'] + global_errors['l1'] + rotated['l1'] + global_errors['l2'] + rotated['l2_9'],

        'l2_u': rotated['l0'] + global_errors['l1'] + rotated['l1'] + global_errors['l2'] + rotated['l2_u'],
        'l2_d': rotated['l0'] + global_errors['l1'] + rotated['l1'] + global_errors['l2'] + rotated['l2_d'],

        'r1_16': rotated['r0'] + global_errors['r1'] + rotated['r1_16'],
        'r1_15': rotated['r0'] + global_errors['r1'] + rotated['r1_15'],
        'r1_14': rotated['r0'] + global_errors['r1'] + rotated['r1_14'],

        'r2_mid': rotated['r0'] + global_errors['r1'] + rotated['r1'] + global_errors['r2'] + rotated['r2'],
        'r2_13': rotated['r0'] + global_errors['r1'] + rotated['r1'] + global_errors['r2'] + rotated['r2_13'],
        'r2_12': rotated['r0'] + global_errors['r1'] + rotated['r1'] + global_errors['r2'] + rotated['r2_12'],
        'r2_11': rotated['r0'] + global_errors['r1'] + rotated['r1'] + global_errors['r2'] + rotated['r2_11'],

        'r2_u': rotated['r0'] + global_errors['r1'] + rotated['r1'] + global_errors['r2'] + rotated['r2_u'],
        'r2_d': rotated['r0'] + global_errors['r1'] + rotated['r1'] + global_errors['r2'] + rotated['r2_d'],

        'klh': rotated['l0'] + global_errors['l1'] + rotated['l1'] + global_errors['l2'] + rotated['l2_u'] + global_errors['l3'] + rotated['klh'],
        'k_lu': rotated['l0'] + global_errors['l1'] + rotated['l1'] + global_errors['l2'] + rotated['l2_u'] + global_errors['l3'],
        'k_ld': rotated['l0'] + global_errors['l1'] + rotated['l1'] + global_errors['l2'] + rotated['l2_u'] + global_errors['l3'] + rotated['k_ld'],
        'k_ru': rotated['l0'] + global_errors['l1'] + rotated['l1'] + global_errors['l2'] + rotated['l2_u'] + global_errors['l3'] + rotated['k_ru'],
        'k_rd': rotated['l0'] + global_errors['l1'] + rotated['l1'] + global_errors['l2'] + rotated['l2_u'] + global_errors['l3'] + rotated['k_rd'],
    }

    # Assign ring joint coordinates.
    block_u[3] = sum_points['l1_4']
    block_u[4] = sum_points['l1_5']
    block_u[5] = sum_points['l1_6']
    block_u[6] = sum_points['l2_7']
    block_u[7] = sum_points['l2_8']
    block_u[8] = sum_points['l2_9']

    block_u[15] = sum_points['r1_16']
    block_u[14] = sum_points['r1_15']
    block_u[13] = sum_points['r1_14']
    block_u[12] = sum_points['r2_13']
    block_u[11] = sum_points['r2_12']
    block_u[10] = sum_points['r2_11']

    # K ring hole
    block_u[9] = v(0.0, 5850.0, 750.0)

    theta_rad_sum = s(0.0) # radius

    return block_u, block_d, degrees, standards, theta_rad_sum
