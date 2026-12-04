import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.interpolate import griddata
from utils import read_lines, load_tsv


def _format_barcode(x, y):
    x_str = str(int(x)) if float(x).is_integer() else str(x)
    y_str = str(int(y)) if float(y).is_integer() else str(y)
    return f"{x_str}x{y_str}"


def get_not_in_tissue_coords(coords, img_xy):
    img_x, img_y = img_xy
    coords_arr = np.asarray(coords, dtype=img_x.dtype)
    in_tissue = set(zip(coords_arr[:, 0].tolist(), coords_arr[:, 1].tolist()))

    not_in_tissue_coords = []
    not_in_tissue_index = []
    for i in range(img_x.shape[0]):
        for j in range(img_x.shape[1]):
            x_val, y_val = img_x[i, j], img_y[i, j]
            if (x_val, y_val) not in in_tissue:
                not_in_tissue_coords.append([x_val, y_val])
                not_in_tissue_index.append([i, j])
    return not_in_tissue_coords, np.array(not_in_tissue_index, dtype=int)


def get10Xtestset(test_counts, test_coords):
    test_counts = np.asarray(test_counts)
    test_coords = np.asarray(test_coords)
    delta_x, delta_y = 1, 2
    x_min = test_coords[:, 0].min() - test_coords[:, 0].min() % 2
    y_min = test_coords[:, 1].min() - test_coords[:, 1].min() % 2

    test_input_x, test_input_y = np.mgrid[
        x_min:test_coords[:, 0].max() + delta_x:delta_x,
        y_min:test_coords[:, 1].max() + delta_y:delta_y,
    ]
    test_input_y[1::2] += delta_y / 2

    _, not_in_tissue_xy = get_not_in_tissue_coords(test_coords, (test_input_x, test_input_y))
    has_outside = not_in_tissue_xy.size > 0
    if has_outside:
        not_in_tissue_x, not_in_tissue_y = not_in_tissue_xy[:, 0], not_in_tissue_xy[:, 1]

    test_set = np.empty(
        (test_counts.shape[1], test_input_x.shape[0], test_input_x.shape[1]),
        dtype=test_counts.dtype,
    )
    for i in range(test_counts.shape[1]):
        test_data = griddata(
            test_coords, test_counts[:, i], (test_input_x, test_input_y), method="nearest"
        )
        if has_outside:
            test_data[not_in_tissue_x, not_in_tissue_y] = 0
        test_set[i] = test_data
    return test_set


def getHRSGE(gene_set):
    _, h, w = gene_set.shape
    gene_tensor = torch.as_tensor(gene_set, dtype=torch.float32).unsqueeze(1)
    hr_gene_set = F.interpolate(
        gene_tensor, size=(2 * h - 1, 2 * w - 1), mode="bilinear", align_corners=False
    )
    return hr_gene_set.squeeze(1)


def get_10X_position_info(integral_coords):
    integral_coords = np.asarray(integral_coords)
    delta_x, delta_y = 1, 2
    x_min = integral_coords[:, 0].min() - integral_coords[:, 0].min() % 2
    y_min = integral_coords[:, 1].min() - integral_coords[:, 1].min() % 2
    y_grid = np.arange(y_min, integral_coords[:, 1].max() + delta_y, delta_y)

    imputed_x, imputed_y = np.mgrid[
        x_min:integral_coords[:, 0].max() + delta_x:delta_x / 2,
        y_min:y_grid[-1] + delta_y:delta_y / 2,
    ]
    imputed_y[1::2] -= delta_y / 4
    for i in range(2, imputed_y.shape[0], 4):
        imputed_y[i:i + 2] += delta_y / 2

    # Build lookup sets on the hexagonal grid to identify interpolated spots
    # with fewer than two measured neighbors in O(N) time and memory.
    flat_x = imputed_x.reshape(-1).astype(np.float32)
    flat_y = imputed_y.reshape(-1).astype(np.float32)
    grid_points = set(zip(flat_x.tolist(), flat_y.tolist()))
    observed_points = {
        (np.float32(int(v[0])), np.float32(int(v[1]))) for v in integral_coords
    } & grid_points

    neighbor_offsets = (
        (0.0, -delta_y / 2),
        (0.0, delta_y / 2),
        (-delta_x / 2, -delta_y / 4),
        (-delta_x / 2, delta_y / 4),
        (delta_x / 2, -delta_y / 4),
        (delta_x / 2, delta_y / 4),
    )

    not_in_tissue_coords = []
    for x_val, y_val in zip(flat_x.tolist(), flat_y.tolist()):
        pt = (x_val, y_val)
        if pt in observed_points:
            continue
        n_obs_neighbors = sum(
            1 for dx, dy in neighbor_offsets if (x_val + dx, y_val + dy) in observed_points
        )
        if n_obs_neighbors < 2:
            not_in_tissue_coords.append([np.float32(x_val), np.float32(y_val)])

    return [imputed_x, imputed_y, not_in_tissue_coords]


def img2expr(imputed_img, gene_ids, integral_coords, position_info):
    imputed_x, imputed_y, not_in_tissue_coords = position_info
    imputed_arr = imputed_img.numpy() if isinstance(imputed_img, torch.Tensor) else np.asarray(imputed_img)

    excluded = {(float(p[0]), float(p[1])) for p in not_in_tissue_coords}

    rows_counts = []
    rows_coords = []
    barcodes = []
    for i in range(imputed_arr.shape[1]):
        for j in range(imputed_arr.shape[2]):
            sx, sy = imputed_x[i, j], imputed_y[i, j]
            if (float(sx), float(sy)) in excluded:
                continue
            barcodes.append(_format_barcode(sx, sy))
            rows_counts.append(imputed_arr[:, i, j])
            rows_coords.append((sx, sy))

    imputed_counts = pd.DataFrame(rows_counts, index=barcodes, columns=gene_ids)
    imputed_coords = pd.DataFrame(rows_coords, index=barcodes, columns=["array_row", "array_col"])
    return imputed_counts, imputed_coords


def get_data(prefix):
    gene_names = read_lines(f"{prefix}gene-names.txt")
    cnts = load_tsv(f"{prefix}cnts.csv")
    cnts = cnts.iloc[:, cnts.var().to_numpy().argsort()[::-1]]
    cnts = cnts[gene_names]
    locs, meta = get_locs(prefix)
    return cnts, locs, meta


def get_locs(prefix):
    locs_raw = load_tsv(f"{prefix}locs.csv")
    x_phys = locs_raw["x"].values.astype(float)
    y_phys = locs_raw["y"].values.astype(float)

    def find_robust_step_and_offset(data):
        unique_vals = np.sort(np.unique(data.round(1)))
        diffs = np.diff(unique_vals)
        real_steps = diffs[diffs > 30]
        step = np.median(real_steps) if len(real_steps) > 0 else 100.0
        offset = np.min(data) % step
        return step, offset

    x_step, x_offset = find_robust_step_and_offset(x_phys)
    y_step, y_offset = find_robust_step_and_offset(y_phys)

    locs_v = np.stack([x_phys // x_step, y_phys // y_step], -1)
    meta = {
        "x_step": x_step,
        "y_step": y_step,
        "x_offset": x_offset,
        "y_offset": y_offset,
    }
    return locs_v, meta


def main(prefix):
    cnts, locs, meta = get_data(prefix)
    print(f"Meta Info: {meta}")

    test_set = get10Xtestset(cnts, locs)
    hr_test_set = getHRSGE(test_set)
    hr_locs = get_10X_position_info(locs)

    hr_test_set = F.pad(hr_test_set, (0, 1, 0, 1, 0, 0), mode="constant", value=0)
    imputed_counts, imputed_coords = img2expr(hr_test_set, cnts.columns, locs, hr_locs)

    imputed_counts.to_csv(f"{prefix}HRcnts.csv")

    imputed_coords.columns = ["x", "y"]
    imputed_coords["x"] = imputed_coords["x"] * meta["x_step"] + meta["x_offset"]
    imputed_coords["y"] = imputed_coords["y"] * meta["y_step"] + meta["y_offset"]
    imputed_coords.to_csv(f"{prefix}HRlocs.csv")

    print(f"Total Spots: {len(imputed_coords)}")


def run_get_hr(config):
    main(config["global"]["directory"])
