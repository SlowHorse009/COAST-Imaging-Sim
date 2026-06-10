# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import shutil
import sys
import time
from datetime import datetime
from multiprocessing import Pool, cpu_count
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from coast_imaging_sim.project_paths import IMAGING_RUNS_DIR, PROJECT_ROOT, latest_planner_run, resolve_spacecraft_dir

CORE_MODULE_DIR = Path(__file__).resolve().parents[2] / "COAST-Core"
if str(CORE_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_MODULE_DIR))

from coast_core.schema.run_manifest import build_run_manifest


VALID_RENDER_MODES = ("baseline", "stealth", "both")

DEFAULT_RENDER_SETTINGS = {
    "camera": {
        "detector_cols": 1024,
        "detector_rows": 1024,
        "pixel_pitch_m": 6.5e-6,
        "fov_deg": 0.076,
        "aperture_m": 0.50,
        "bitdepth": 12,
        "read_noise_e": 13.0,
        "dark_current_e_s": 30.0,
        "full_well_e": 40000,
        "quantum_efficiency": 0.5,
        "transmission": 1.0,
        "psf_sigma_px": 0.0,
        "psf_type": "gaussian",
    },
    "radiometry": {
        "waveband_nm": [480, 550, 670],
        "integration_time_sec": 0.020,
        "noise_equivalent_irradiance_si": 1.0e-11,
        "core_sigma_px": 0.7,
        "glare_sigma_px": 15.0,
        "glare_fraction": 0.03,
    },
    "rendering": {
        "supersampling": 1,
        "render_region_px": None,
    },
}


def evaluate_stealth_metrics(dig_img, max_adu=4095, bg_threshold=50):
    from scipy.stats import entropy
    from skimage.filters import threshold_otsu

    image = np.asarray(dig_img, dtype=float)
    max_val = float(np.max(image))
    mean_val = float(np.mean(dig_img))
    total_image_energy = float(np.sum(image))
    saturated_pixel_count = int(np.sum(image >= max_adu))

    hist, _ = np.histogram(dig_img, bins=int(max_adu) + 1, range=(0, int(max_adu) + 1))
    prob = hist[hist > 0] / np.sum(hist)
    global_entropy = float(entropy(prob, base=2))

    otsu_thresh = None
    try:
        otsu_thresh = threshold_otsu(dig_img)
        target_pixel_count = int(np.sum(dig_img > otsu_thresh))
    except Exception:
        target_pixel_count = 0

    target_pixels_global = dig_img[dig_img > bg_threshold]
    bg_pixels_global = dig_img[dig_img <= bg_threshold]
    global_snr = 0.0
    target_background_contrast = 0.0
    if len(target_pixels_global) > 0 and len(bg_pixels_global) > 0:
        std_bg = np.std(bg_pixels_global)
        mean_target = float(np.mean(target_pixels_global))
        mean_bg = float(np.mean(bg_pixels_global))
        if std_bg > 0:
            global_snr = float(mean_target / std_bg)
        target_background_contrast = float((mean_target - mean_bg) / (mean_bg + 1e-12))

    if otsu_thresh is not None:
        bright_threshold = max(float(otsu_thresh), 0.5 * max_val)
    else:
        bright_threshold = max(float(bg_threshold), 0.5 * max_val)
    bright_spot_area_pixels = int(np.sum(image > bright_threshold))

    return {
        "max_adu": max_val,
        "peak_pixel_value": max_val,
        "mean_adu": mean_val,
        "total_image_energy": total_image_energy,
        "saturated_pixel_count": saturated_pixel_count,
        "global_entropy": global_entropy,
        "otsu_pixels": target_pixel_count,
        "target_background_contrast": target_background_contrast,
        "bright_spot_area_pixels": bright_spot_area_pixels,
        "solar_array_bright_spot_area_pixels": bright_spot_area_pixels,
        "global_snr": global_snr,
        "snr": global_snr,
    }


def load_part_data(spacecraft_dir: Path, obj_name: str, save_verts=False):
    from coast_imaging_sim.rendering.meshes import Mesh

    path = spacecraft_dir / obj_name
    if not path.exists():
        raise FileNotFoundError(f"Missing spacecraft mesh: {path}")

    mesh = Mesh.loadFromOBJ(str(path), sf=1, frame=None)
    verts_copy = mesh.vertices.copy() if save_verts else None
    return mesh, verts_copy


def create_gif_from_folder(source_folder: Path, output_gif_name: Path, duration=0.03):
    import imageio

    filenames = sorted(glob.glob(str(source_folder / "*.png")))
    if not filenames:
        print(f"[!] No PNG frames found for GIF: {source_folder}")
        return

    images = [imageio.imread(filename) for filename in filenames]
    imageio.mimsave(output_gif_name, images, duration=duration, loop=0)
    print(f"[*] GIF saved: {output_gif_name}")


def load_json_config(config_path: str | Path | None) -> dict:
    if config_path is None:
        return {}

    path = Path(config_path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Imaging config not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def apply_config_defaults(args):
    config = load_json_config(args.config)
    for key in ("sat_model", "frame_step", "workers", "clean", "mode"):
        value = config.get(key)
        if value is not None and getattr(args, key) == parser_defaults()[key]:
            setattr(args, key, value)
    return config


def parser_defaults() -> dict:
    return {
        "sat_model": "GEOLite",
        "frame_step": 10,
        "workers": None,
        "clean": False,
        "mode": "stealth",
    }


def deep_update(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def render_settings_from_config(config: dict) -> dict:
    settings = copy.deepcopy(DEFAULT_RENDER_SETTINGS)
    for section in ("camera", "radiometry", "rendering"):
        if isinstance(config.get(section), dict):
            settings[section] = deep_update(settings[section], config[section])
    return settings


def load_spacecraft_parts(sat_model: str):
    from coast_imaging_sim.radiometry.reflectance_funcs import BRDF

    spacecraft_dir = resolve_spacecraft_dir(sat_model)
    config_path = spacecraft_dir / "sat_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing spacecraft config: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        full_config = json.load(file)
    global_settings = full_config.get("global_settings", {})
    mesh_source_model = global_settings.get("mesh_source_model") or global_settings.get("mesh_model")
    mesh_dir = resolve_spacecraft_dir(mesh_source_model) if mesh_source_model else spacecraft_dir
    components_config = full_config.get("components", full_config)

    parts_data = []
    for obj_name, params in components_config.items():
        if obj_name == "global_settings":
            continue

        mat = BRDF.ashikhmin_shirley(
            kd=params.get("rdiff", 0.1),
            ks=params.get("rspec", 0.5),
            nu=params.get("nu", 100),
            nv=params.get("nv", 100),
        )

        is_rotatable = params.get("is_rotatable", False)
        mesh, init_verts = load_part_data(mesh_dir, obj_name, save_verts=is_rotatable)
        parts_data.append(
            {
                "name": obj_name,
                "mesh": mesh,
                "material": mat,
                "is_rotatable": is_rotatable,
                "init_verts": init_verts,
            }
        )

    return parts_data


def render_worker(args):
    import matplotlib
    import scipy.ndimage
    from scipy.spatial.transform import Rotation as R

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from coast_imaging_sim.cameras.cameras import Camera
    from coast_imaging_sim.coremaths.frame import Frame
    from coast_imaging_sim.coremaths.vector import Vec3
    from coast_imaging_sim.rendering.lights import Light
    from coast_imaging_sim.rendering.renderables import RenderableObject, RenderableScene
    from coast_imaging_sim.rendering.renderer import Renderer

    worker_id, frame_indices, traj_data, subdir_dict, sat_model, render_settings, skip_diagnostics = args
    if frame_indices:
        print(f"[Worker {worker_id}] frames {frame_indices[0]}-{frame_indices[-1]}")

    parts_data = load_spacecraft_parts(sat_model)

    camera_cfg = render_settings["camera"]
    radiometry_cfg = render_settings["radiometry"]
    rendering_cfg = render_settings.get("rendering", {})

    pixel_pitch = float(camera_cfg.get("pixel_pitch_m", 6.5e-6))
    dc = int(camera_cfg.get("detector_cols", 1024))
    dr = int(camera_cfg.get("detector_rows", 1024))
    sensor_width = dc * pixel_pitch
    sensor_height = dr * pixel_pitch
    fov_deg = float(camera_cfg.get("fov_deg", 0.076))

    cam = Camera.pinhole((fov_deg, fov_deg), dc, dr, dwx=sensor_width, dwy=sensor_height, degrees=True)
    cam.epd = float(camera_cfg.get("aperture_m", 0.50))
    cam.bitdepth = int(camera_cfg.get("bitdepth", 12))
    cam.nr = float(camera_cfg.get("read_noise_e", 13.0))
    cam.jd = float(camera_cfg.get("dark_current_e_s", 30.0))
    cam.fwc = int(camera_cfg.get("full_well_e", 40000))
    cam.qe = float(camera_cfg.get("quantum_efficiency", 0.5))
    cam.tr = float(camera_cfg.get("transmission", 1.0))
    cam.psfSigma = float(camera_cfg.get("psf_sigma_px", 0.0))
    cam.psfType = str(camera_cfg.get("psf_type", "gaussian"))
    max_adu = 2**cam.bitdepth - 1

    waveband_def = list(radiometry_cfg.get("waveband_nm", [480, 550, 670]))
    ref_nei_si = float(radiometry_cfg.get("noise_equivalent_irradiance_si", 1.0e-11))
    payload_integration_time_sec = float(radiometry_cfg.get("integration_time_sec", 0.020))
    core_sigma_px = float(radiometry_cfg.get("core_sigma_px", 0.7))
    glare_sigma_px = float(radiometry_cfg.get("glare_sigma_px", 15.0))
    glare_fraction = float(radiometry_cfg.get("glare_fraction", 0.03))
    render_sf = max(1, int(rendering_cfg.get("supersampling", 1)))
    render_region_px = rendering_cfg.get("render_region_px")
    render_lim = None
    if render_region_px is not None:
        region_size = max(1, int(render_region_px))
        center_col = dc // 2
        center_row = dr // 2
        half_region = region_size // 2
        render_lim = (
            max(0, center_col - half_region),
            min(dc, center_col - half_region + region_size),
            max(0, center_row - half_region),
            min(dr, center_row - half_region + region_size),
        )
    light = Light.sunPointSource(Vec3([1, 0, 0]))

    worker_metrics = {}
    total = len(frame_indices)
    for count, idx in enumerate(frame_indices, start=1):
        np.random.seed(idx)

        raw_sun = traj_data["sun"][idx]
        raw_cam = traj_data["obsat"][idx]
        raw_rot_vec = traj_data["panel_rot"][idx]

        rot_matrix = None
        if raw_rot_vec is not None and np.all(np.isfinite(raw_rot_vec)):
            rot_matrix = R.from_rotvec(raw_rot_vec).as_matrix()

        current_frame_objects = []
        for part in parts_data:
            if part["is_rotatable"] and rot_matrix is not None:
                part["mesh"].vertices[:] = part["init_verts"] @ rot_matrix.T
            current_frame_objects.append(RenderableObject.renderableMesh(part["mesh"], part["material"], None))

        light.pos = Vec3(raw_sun) * 1000.0
        scene = RenderableScene(current_frame_objects, light)

        cam_pos_m = Vec3(raw_cam) * 1000.0
        if cam_pos_m.length > 1e-6:
            w_vec = -cam_pos_m.norm
            up_vec = Vec3([0, 0, 1])
            u_vec = up_vec.cross(w_vec)
            if u_vec.length < 1e-6:
                up_vec = Vec3([0, 1, 0])
                u_vec = up_vec.cross(w_vec)
            u_vec = u_vec.norm
            v_vec = w_vec.cross(u_vec).norm
            cam.frame = Frame(u_vec, v_vec, w_vec, origin=cam_pos_m)

        rad_raw = Renderer.radianceMS(scene, cam, [waveband_def], sf=render_sf, lim=render_lim, raw=False)[0]
        if rad_raw.ndim == 1:
            side = int(np.sqrt(rad_raw.size))
            rad_raw = rad_raw.reshape(side, side)
        np.save(Path(subdir_dict["raw_radiance"]) / f"frame_{idx:04d}.npy", rad_raw.astype(np.float32))

        if not skip_diagnostics:
            rad_vis = rad_raw / (rad_raw.max() if rad_raw.max() > 0 else 1.0)
            rad_vis = np.power(np.clip(rad_vis, 0, 1), 1 / 2.2)
            plt.imsave(Path(subdir_dict["debug_linear"]) / f"frame_{idx:04d}.png", rad_vis, cmap="inferno")

            rad_log = np.log10(rad_raw + 1.0)
            rad_log_disp = rad_log / (rad_log.max() if rad_log.max() > 0 else 1.0)
            plt.imsave(Path(subdir_dict["debug_log"]) / f"frame_{idx:04d}.png", rad_log_disp, cmap="inferno")

        rad_core = scipy.ndimage.gaussian_filter(rad_raw, sigma=core_sigma_px)
        rad_glare = scipy.ndimage.gaussian_filter(rad_raw, sigma=glare_sigma_px)
        rad_optical = (1.0 - glare_fraction) * rad_core + glare_fraction * rad_glare
        noise_map = np.random.normal(0, ref_nei_si, rad_optical.shape)
        rad_final = np.maximum(rad_optical + noise_map, 0)

        flux = cam.convertRadianceImageToEquivalentFlux(rad_final)
        dig_img = cam.image(flux, payload_integration_time_sec, waveband_def[1])
        np.save(Path(subdir_dict["raw_adu"]) / f"frame_{idx:04d}.npy", dig_img)

        worker_metrics[idx] = evaluate_stealth_metrics(dig_img, max_adu=max_adu)

        img_display = np.power(np.clip(dig_img.astype(float) / max_adu, 0, 1), 1 / 2.2)
        plt.imsave(Path(subdir_dict["imaging_data"]) / f"frame_{idx:04d}.png", img_display, cmap="gray")

        if total > 10 and count % max(1, total // 10) == 0:
            print(f"[Worker {worker_id}] {count}/{total}")

    return worker_metrics


def resolve_trajectory_csv(args) -> Path:
    if args.trajectory_csv:
        path = Path(args.trajectory_csv)
        if not path.is_absolute() and not path.exists():
            path = PROJECT_ROOT / path
    elif args.planner_run:
        planner_run = Path(args.planner_run)
        if not planner_run.is_absolute() and not planner_run.exists():
            planner_run = PROJECT_ROOT / planner_run
        path = planner_run / "trajectory_high_freq.csv"
        if not path.exists():
            path = planner_run / "trajectory_1hz.csv"
        if not path.exists():
            path = planner_run / "high_freq_path_1Hz.csv"
    elif args.latest_planner_run:
        latest_run = latest_planner_run()
        if latest_run is None:
            raise FileNotFoundError("No planner run found under runs/planner.")
        path = latest_run / "trajectory_high_freq.csv"
        if not path.exists():
            path = latest_run / "trajectory_1hz.csv"
        if not path.exists():
            path = latest_run / "high_freq_path_1Hz.csv"
    else:
        raise ValueError("Pass --trajectory-csv, --planner-run, or --latest-planner-run.")

    if not path.exists():
        raise FileNotFoundError(f"Trajectory CSV not found: {path}")
    return path


def make_output_dir(args, trajectory_csv: Path) -> Path:
    if args.output_dir:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir
    else:
        run_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = IMAGING_RUNS_DIR / f"run_{run_time}"

    output_dir.mkdir(parents=True, exist_ok=True)
    source_marker = output_dir / "source_trajectory.txt"
    source_marker.write_text(str(trajectory_csv), encoding="utf-8")
    return output_dir


def source_planner_run(trajectory_csv: Path) -> Path | None:
    parent = trajectory_csv.parent
    if parent.name.startswith("run_") and parent.parent.name == "planner":
        return parent
    return None


def copy_source_planner_config(output_dir: Path, planner_run: Path | None) -> str | None:
    if planner_run is None:
        return None

    for candidate in sorted(planner_run.glob("config_backup.*")):
        target = output_dir / f"source_planner_{candidate.name}"
        shutil.copyfile(candidate, target)
        return target.name

    return None


def _vector_columns(df: pd.DataFrame, stem: str, mode: str, legacy_stem: str | None = None) -> list[str]:
    mode_columns = [f"{stem}_{mode}_{axis}" for axis in ("x", "y", "z")]
    if all(column in df.columns for column in mode_columns):
        return mode_columns
    if legacy_stem is not None:
        legacy_columns = [f"{legacy_stem}_{axis}" for axis in ("x", "y", "z")]
        if all(column in df.columns for column in legacy_columns):
            return legacy_columns
    raise ValueError(f"Trajectory CSV missing {mode} vector columns for {stem}.")


def _panel_rot_columns(df: pd.DataFrame, mode: str) -> list[str]:
    columns = [f"sa_rot_{mode}_{idx}" for idx in (1, 2, 3)]
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Trajectory CSV missing {mode} solar-array columns: {missing}")
    return columns


def load_trajectory(csv_path: Path, frame_step: int, mode: str):
    df = pd.read_csv(csv_path)
    if "time_elapsed_min" not in df.columns:
        raise ValueError("Trajectory CSV missing column: time_elapsed_min")

    sun_columns = _vector_columns(df, "vec_sun_body", mode, legacy_stem="vec_sun_body" if mode == "stealth" else None)
    obsat_columns = _vector_columns(
        df,
        "vec_obsat_body",
        mode,
        legacy_stem="vec_obsat_body" if mode == "stealth" else None,
    )
    panel_columns = _panel_rot_columns(df, mode)
    sun_traj = df[sun_columns].values[::frame_step]
    obsat_traj = df[obsat_columns].values[::frame_step]
    panel_rot_traj = df[panel_columns].values[::frame_step]
    original_time_min = df["time_elapsed_min"].values[::frame_step]

    return df, original_time_min, {"sun": sun_traj, "obsat": obsat_traj, "panel_rot": panel_rot_traj}


def render_modes_from_arg(mode: str) -> list[str]:
    mode = str(mode).strip().lower()
    if mode == "both":
        return ["baseline", "stealth"]
    if mode in ("baseline", "stealth"):
        return [mode]
    raise ValueError(f"Unsupported render mode: {mode!r}. Expected one of {VALID_RENDER_MODES}.")


def mode_subdirs(output_dir: Path, mode: str, legacy_stealth: bool = False) -> dict[str, Path]:
    if legacy_stealth and mode == "stealth":
        return {
            "debug_linear": output_dir / "diagnostics_radiance_linear",
            "debug_log": output_dir / "diagnostics_radiance_log",
            "imaging_data": output_dir / "synthesized_payload_images",
            "raw_radiance": output_dir / "raw_radiance_arrays",
            "raw_adu": output_dir / "raw_adu_arrays",
        }
    return {
        "debug_linear": output_dir / f"{mode}_diagnostics_radiance_linear",
        "debug_log": output_dir / f"{mode}_diagnostics_radiance_log",
        "imaging_data": output_dir / f"{mode}_synthesized_payload_images",
        "raw_radiance": output_dir / f"{mode}_raw_radiance_arrays",
        "raw_adu": output_dir / f"{mode}_raw_adu_arrays",
    }


def metrics_records_from_worker_results(results_list, original_time_min):
    all_frames_metrics = {}
    for worker_dict in results_list:
        all_frames_metrics.update(worker_dict)

    records = []
    for i, idx in enumerate(sorted(all_frames_metrics.keys())):
        metrics = all_frames_metrics[idx]
        records.append(
            {
                "frame_index": idx,
                "time_elapsed_min": original_time_min[i],
                "max_adu": metrics["max_adu"],
                "peak_pixel_value": metrics.get("peak_pixel_value", metrics["max_adu"]),
                "mean_adu": metrics["mean_adu"],
                "total_image_energy": metrics.get("total_image_energy", 0.0),
                "saturated_pixel_count": metrics.get("saturated_pixel_count", 0),
                "global_entropy": metrics["global_entropy"],
                "otsu_pixels": metrics["otsu_pixels"],
                "target_background_contrast": metrics.get("target_background_contrast", 0.0),
                "bright_spot_area_pixels": metrics.get("bright_spot_area_pixels", metrics["otsu_pixels"]),
                "solar_array_bright_spot_area_pixels": metrics.get(
                    "solar_array_bright_spot_area_pixels",
                    metrics.get("bright_spot_area_pixels", metrics["otsu_pixels"]),
                ),
                "global_snr": metrics["global_snr"],
                "snr": metrics.get("snr", metrics["global_snr"]),
            }
        )
    return records


def run_imaging(args):
    imaging_config = apply_config_defaults(args)
    render_settings = render_settings_from_config(imaging_config)
    trajectory_csv = resolve_trajectory_csv(args)
    output_dir = make_output_dir(args, trajectory_csv)
    modes = render_modes_from_arg(args.mode)
    mode_data = {}
    df = None
    for mode in modes:
        mode_df, original_time_min, traj_data = load_trajectory(trajectory_csv, args.frame_step, mode)
        df = mode_df if df is None else df
        mode_data[mode] = {
            "original_time_min": original_time_min,
            "traj_data": traj_data,
        }
    spacecraft_dir = resolve_spacecraft_dir(args.sat_model)
    spacecraft_config = spacecraft_dir / "sat_config.json"
    if not spacecraft_config.exists():
        raise FileNotFoundError(f"Missing spacecraft config: {spacecraft_config}")

    config_resolved_path = output_dir / "config_resolved.json"
    config_resolved_path.write_text(
        json.dumps(
            {
                "config": str(args.config) if args.config else None,
                "resolved": {
                    "trajectory_csv": str(trajectory_csv),
                    "sat_model": args.sat_model,
                    "frame_step": args.frame_step,
                    "workers": args.workers,
                    "clean": args.clean,
                    "skip_diagnostics": args.skip_diagnostics,
                    "validate_only": args.validate_only,
                    "mode": args.mode,
                    "render_modes": modes,
                    "render_settings": render_settings,
                },
                "config_values": imaging_config,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    planner_run = source_planner_run(trajectory_csv)
    source_planner_config = copy_source_planner_config(output_dir, planner_run)

    if args.validate_only:
        validation = {
            "trajectory_csv": str(trajectory_csv),
            "output_dir": str(output_dir),
            "sat_model": args.sat_model,
            "spacecraft_dir": str(spacecraft_dir),
            "frame_step": args.frame_step,
            "source_rows": int(len(df)),
            "render_frames": {
                mode: int(len(mode_data[mode]["traj_data"]["sun"]))
                for mode in modes
            },
        }
        (output_dir / "validated_inputs.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
        run_manifest = build_run_manifest(
            run_id=output_dir.name,
            stage="imaging",
            output_dir=output_dir,
            config=args.config,
            resolved_config=config_resolved_path,
            root=PROJECT_ROOT,
            inputs={
                "trajectory_csv": str(trajectory_csv),
                "source_planner_run": str(planner_run) if planner_run else None,
                "source_planner_config_backup": source_planner_config,
                "spacecraft_config": str(spacecraft_config),
            },
            outputs={
                "validated_inputs": "validated_inputs.json",
            },
            metadata={
                "mode": "validate_only",
                "render_modes": modes,
                "frame_step": args.frame_step,
                "skip_diagnostics": args.skip_diagnostics,
                "render_frames": validation["render_frames"],
            },
        )
        (output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
        print(f"[*] Imaging validation complete: {output_dir}")
        return output_dir

    print(f"[*] Trajectory CSV: {trajectory_csv}")
    print(f"[*] Output dir: {output_dir}")
    output_files = {}
    gif_duration = 0.02 if args.frame_step == 1 else 0.05 * args.frame_step
    legacy_stealth = modes == ["stealth"]

    for mode in modes:
        traj_data = mode_data[mode]["traj_data"]
        original_time_min = mode_data[mode]["original_time_min"]
        subdirs = mode_subdirs(output_dir, mode, legacy_stealth=legacy_stealth)
        active_subdirs = {
            key: path
            for key, path in subdirs.items()
            if not args.skip_diagnostics or key not in ("debug_linear", "debug_log")
        }
        for path in active_subdirs.values():
            if path.exists() and args.clean:
                shutil.rmtree(path)
            path.mkdir(parents=True, exist_ok=True)

        total_frames = len(traj_data["sun"])
        num_processes = args.workers or max(1, cpu_count() - 2)
        num_processes = max(1, min(num_processes, total_frames))

        print(f"[*] Rendering mode: {mode}")
        print(f"[*] Frames: {total_frames} from {len(df)} rows, frame_step={args.frame_step}")
        print(f"[*] Workers: {num_processes}")

        all_indices = list(range(total_frames))
        chunk_size = int(np.ceil(total_frames / num_processes))
        chunks = [all_indices[i : i + chunk_size] for i in range(0, total_frames, chunk_size)]
        tasks = [
            (
                i,
                chunk,
                traj_data,
                {k: str(v) for k, v in subdirs.items()},
                args.sat_model,
                render_settings,
                args.skip_diagnostics,
            )
            for i, chunk in enumerate(chunks)
            if chunk
        ]

        start_time = time.time()
        if num_processes == 1:
            results_list = [render_worker(task) for task in tasks]
        else:
            with Pool(processes=num_processes) as pool:
                results_list = pool.map(render_worker, tasks)
        print(f"[*] {mode} rendering complete in {time.time() - start_time:.2f} s")

        metrics_records = metrics_records_from_worker_results(results_list, original_time_min)
        metrics_csv_path = output_dir / f"{mode}_metrics_timeline.csv"
        pd.DataFrame(metrics_records).to_csv(metrics_csv_path, index=False)
        print(f"[*] Metrics saved: {metrics_csv_path}")

        gif_path = output_dir / f"simulated_imaging_sequence_{mode}.gif"
        create_gif_from_folder(subdirs["imaging_data"], gif_path, duration=gif_duration)
        output_files[mode] = {
            "metrics": metrics_csv_path.name,
            "gif": gif_path.name,
            "images": f"{subdirs['imaging_data'].name}/",
            "raw_radiance_arrays": f"{subdirs['raw_radiance'].name}/",
            "raw_adu_arrays": f"{subdirs['raw_adu'].name}/",
        }
        if not args.skip_diagnostics:
            output_files[mode].update(
                {
                    "diagnostics_radiance_linear": f"{subdirs['debug_linear'].name}/",
                    "diagnostics_radiance_log": f"{subdirs['debug_log'].name}/",
                }
            )

    run_manifest = build_run_manifest(
        run_id=output_dir.name,
        stage="imaging",
        output_dir=output_dir,
        config=args.config,
        resolved_config=config_resolved_path,
        root=PROJECT_ROOT,
        inputs={
            "trajectory_csv": str(trajectory_csv),
            "source_planner_run": str(planner_run) if planner_run else None,
            "source_planner_config_backup": source_planner_config,
            "spacecraft_config": str(spacecraft_config),
        },
        outputs=output_files,
        metadata={
            "render_modes": modes,
            "frame_step": args.frame_step,
            "source_rows": int(len(df)),
            "render_frames": {
                mode: int(len(mode_data[mode]["traj_data"]["sun"]))
                for mode in modes
            },
            "workers": args.workers,
            "skip_diagnostics": args.skip_diagnostics,
            "render_settings": render_settings,
        },
    )
    (output_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    return output_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Run COAST imaging simulation from a planner trajectory.")
    parser.add_argument("--config", default="configs/imaging/imaging_default.json", help="Imaging JSON config.")
    parser.add_argument("--trajectory-csv", default=None, help="Explicit trajectory_high_freq.csv path.")
    parser.add_argument("--planner-run", default=None, help="Planner run directory containing trajectory_high_freq.csv.")
    parser.add_argument("--latest-planner-run", action="store_true", help="Use the newest run under runs/planner explicitly.")
    parser.add_argument("--output-dir", default=None, help="Imaging output directory.")
    parser.add_argument("--sat-model", default="GEOLite", help="Spacecraft model name under data/assets/spacecraft.")
    parser.add_argument("--frame-step", type=int, default=10, help="Use every Nth trajectory row.")
    parser.add_argument("--workers", type=int, default=None, help="Number of render workers.")
    parser.add_argument("--mode", choices=VALID_RENDER_MODES, default="stealth", help="Render baseline, stealth, or both.")
    parser.add_argument("--clean", action="store_true", help="Clean existing output subdirectories.")
    parser.add_argument("--skip-diagnostics", action="store_true", help="Skip linear/log radiance diagnostic PNGs.")
    parser.add_argument("--validate-only", action="store_true", help="Validate inputs without importing render dependencies.")
    return parser.parse_args()


def main():
    run_imaging(parse_args())


if __name__ == "__main__":
    main()
