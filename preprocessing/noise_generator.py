"""Tạo ảnh suy giảm do nhiễu Gaussian/Poisson/speckle, mờ và lượng tử hóa."""

from __future__ import annotations

import csv
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from project_paths import (
    CAPTIONS_PATH,
    IMAGES_DIR,
    NOISY_IMAGES_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    get_noisy_image_map_path,
)

ImageInput = Image.Image | np.ndarray | torch.Tensor

DEFAULT_RANDOM_RANGE = (0.0, 55.0)
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAP_FIELDNAMES = ["image", "clean_path", "noisy_path", "sigma", "noise_mode"]
SUPPORTED_DEGRADATION_MODES = (
    "clean",
    "none",
    "gaussian",
    "awgn",
    "blur",
    "gaussian_blur",
    "motion_blur",
    "poisson",
    "speckle",
    "quantization",
    "combined",
)


def _resolve_rng(
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> np.random.Generator:
    if rng is not None and seed is not None:
        raise ValueError("Specify either 'rng' or 'seed', not both.")
    if rng is not None:
        return rng
    return np.random.default_rng(seed) if seed is not None else np.random.default_rng()


def _check_range(
    bounds: tuple[float, float],
    name: str,
    low_min: float | None = None,
    high_max: float | None = None,
    *,
    integer: bool = False,
) -> tuple[Any, Any]:
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a 2-element (low, high) tuple, got: {bounds!r}")
    low, high = bounds
    if integer:
        if (
            isinstance(low, bool)
            or isinstance(high, bool)
            or not isinstance(low, (int, np.integer))
            or not isinstance(high, (int, np.integer))
        ):
            raise ValueError(f"{name} bounds must be integers, got: {bounds!r}")
        low_v: Any = int(low)
        high_v: Any = int(high)
    else:
        low_v = float(low)
        high_v = float(high)
        if not np.isfinite(low_v) or not np.isfinite(high_v):
            raise ValueError(f"{name} bounds must be finite, got: {bounds!r}")

    if low_v > high_v:
        raise ValueError(f"{name} must satisfy low <= high, got: {bounds!r}")
    if low_min is not None and low_v < low_min:
        raise ValueError(f"{name} lower bound must be >= {low_min}, got: {low_v}")
    if high_max is not None and high_v > high_max:
        raise ValueError(f"{name} upper bound must be <= {high_max}, got: {high_v}")
    return low_v, high_v


def _check_odd_kernel(kernel_size: int) -> int:
    if (
        isinstance(kernel_size, bool)
        or not isinstance(kernel_size, (int, np.integer))
        or kernel_size < 1
        or kernel_size % 2 == 0
    ):
        raise ValueError(f"kernel_size must be a positive odd integer, got: {kernel_size!r}")
    return int(kernel_size)


def _to_hwc_frames(image: ImageInput) -> tuple[list[np.ndarray], dict[str, Any]]:
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
        if arr.size == 0:
            raise ValueError("Input PIL image must not be empty.")
        return [arr], {"kind": "pil"}

    if isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("Input numpy array must not be empty.")
        if image.dtype == np.bool_:
            raise ValueError("Boolean numpy arrays are not supported as images.")
        if image.ndim not in (2, 3):
            raise ValueError(
                f"Expected 2D (H, W) or 3D (H, W, C) numpy array, got shape {image.shape}."
            )
        arr = np.asarray(image, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("Image array must contain only finite pixel values.")
        was_2d = arr.ndim == 2
        if was_2d:
            arr = arr[..., np.newaxis]
        return [arr.copy()], {"kind": "numpy", "orig_dtype": image.dtype, "was_2d": was_2d}

    if isinstance(image, torch.Tensor):
        if image.numel() == 0:
            raise ValueError("Input tensor must not be empty.")
        if not image.is_floating_point():
            raise ValueError(
                f"Expected a floating-point torch.Tensor in [0.0, 1.0], got dtype {image.dtype}."
            )
        if image.ndim not in (3, 4):
            raise ValueError(
                f"Expected 3D (C, H, W) or 4D (B, C, H, W) tensor, got shape {tuple(image.shape)}."
            )
        if not torch.isfinite(image).all():
            raise ValueError("Input tensor must contain only finite values.")

        was_3d = image.ndim == 3
        batch = image.detach().to(device="cpu", dtype=torch.float32)
        if was_3d:
            batch = batch.unsqueeze(0)
        # Nhân 255 để dùng chung các tham số nhiễu viết theo thang [0, 255]
        batch_hwc = batch.permute(0, 2, 3, 1).contiguous().numpy() * 255.0
        frames = [batch_hwc[i].copy() for i in range(batch_hwc.shape[0])]
        return frames, {
            "kind": "tensor",
            "orig_device": image.device,
            "orig_dtype": image.dtype,
            "was_3d": was_3d,
        }

    raise TypeError(
        f"Unsupported image type {type(image).__name__}; expected PIL.Image.Image, "
        "numpy.ndarray, or torch.Tensor."
    )


def _from_hwc_frames(frames: list[np.ndarray], meta: dict[str, Any]) -> ImageInput:
    kind = meta["kind"]
    if kind == "pil":
        return Image.fromarray(np.clip(np.rint(frames[0]), 0.0, 255.0).astype(np.uint8), mode="RGB")

    if kind == "numpy":
        arr = np.clip(frames[0], 0.0, 255.0)
        orig_dtype = meta["orig_dtype"]
        if np.issubdtype(orig_dtype, np.integer):
            info = np.iinfo(orig_dtype)
            arr = np.clip(np.rint(arr), max(0, info.min), min(255, info.max)).astype(orig_dtype)
        else:
            arr = arr.astype(orig_dtype)
        return arr[..., 0] if meta["was_2d"] else arr

    if kind == "tensor":
        chw_list = [np.transpose(np.clip(f, 0.0, 255.0) / 255.0, (2, 0, 1)) for f in frames]
        raw = chw_list[0] if meta["was_3d"] else np.stack(chw_list, axis=0)
        out = torch.clamp(torch.from_numpy(np.ascontiguousarray(raw)), 0.0, 1.0)
        return out.to(device=meta["orig_device"], dtype=meta["orig_dtype"])

    raise RuntimeError(f"Unknown internal frame metadata kind: {kind!r}")


def _apply_to_image(image: ImageInput, transform_fn: Callable[[np.ndarray], np.ndarray]) -> ImageInput:
    frames, meta = _to_hwc_frames(image)
    return _from_hwc_frames([np.clip(transform_fn(f), 0.0, 255.0) for f in frames], meta)


def _convolve_2d_hwc(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    if kh == 1 and kw == 1:
        return np.clip(arr * float(kernel[0, 0]), 0.0, 255.0).astype(np.float32)

    height, width, channels = arr.shape
    pad_h, pad_w = kh // 2, kw // 2
    # Lật kernel hai trục để đúng phép tích chập (F.conv2d mặc định tính tương quan chéo)
    weight = torch.from_numpy(np.ascontiguousarray(kernel[::-1, ::-1], dtype=np.float32))
    weight = weight.view(1, 1, kh, kw).repeat(channels, 1, 1, 1)

    tensor = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0)
    # Ảnh nhỏ hơn phần đệm sẽ gây lỗi ở mode 'reflect', nên tự lùi về 'replicate'
    pad_mode = "reflect" if (height > pad_h and width > pad_w) else "replicate"
    padded = F.pad(tensor, (pad_w, pad_w, pad_h, pad_h), mode=pad_mode)
    out = F.conv2d(padded, weight, groups=channels).squeeze(0).permute(1, 2, 0).contiguous().numpy()
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def _gaussian_noise_frame(frame: np.ndarray, sigma: float, generator: np.random.Generator) -> np.ndarray:
    if sigma == 0:
        return np.clip(frame, 0.0, 255.0).astype(np.float32)
    noise = generator.normal(0.0, float(sigma), size=frame.shape).astype(np.float32)
    return np.clip(frame + noise, 0.0, 255.0).astype(np.float32)


def _poisson_noise_frame(
    frame: np.ndarray,
    peak: float,
    generator: np.random.Generator,
) -> np.ndarray:
    normalized = np.clip(frame, 0.0, 255.0) / 255.0
    noisy = generator.poisson(normalized * peak).astype(np.float32) / peak
    return np.clip(noisy * 255.0, 0.0, 255.0).astype(np.float32)


def _speckle_noise_frame(
    frame: np.ndarray,
    sigma: float,
    generator: np.random.Generator,
) -> np.ndarray:
    noise = generator.normal(0.0, sigma, size=frame.shape).astype(np.float32)
    return np.clip(frame + frame * noise, 0.0, 255.0).astype(np.float32)


def _quantization_frame(frame: np.ndarray, levels: int) -> np.ndarray:
    step = 255.0 / (levels - 1)
    return np.clip(np.rint(frame / step) * step, 0.0, 255.0).astype(np.float32)


def _gaussian_blur_frame(frame: np.ndarray, kernel_size: int, sigma: float | None) -> np.ndarray:
    if kernel_size == 1:
        return np.clip(frame, 0.0, 255.0).astype(np.float32)
    eff_sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1.0) + 0.8 if sigma is None else float(sigma)
    radius = kernel_size // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * (eff_sigma**2))).astype(np.float32)
    kernel /= float(kernel.sum())
    return _convolve_2d_hwc(frame, kernel)


def _motion_blur_frame(
    frame: np.ndarray,
    kernel_size: int,
    angle: float | None,
    generator: np.random.Generator,
) -> np.ndarray:
    if kernel_size == 1:
        return np.clip(frame, 0.0, 255.0).astype(np.float32)
    eff_angle = float(generator.uniform(0.0, 360.0)) if angle is None else float(angle)
    base_kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    base_kernel[kernel_size // 2, :] = 1.0 / float(kernel_size)

    rotated = Image.fromarray(base_kernel, mode="F").rotate(
        eff_angle, resample=Image.Resampling.BILINEAR, expand=False
    )
    kernel = np.clip(np.asarray(rotated, dtype=np.float32), 0.0, None)
    total = float(kernel.sum())
    kernel = (kernel / total).astype(np.float32) if total > 1e-6 else base_kernel
    return _convolve_2d_hwc(frame, kernel)


def add_awgn_to_array(
    clean_array: np.ndarray,
    sigma: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Thêm nhiễu Gaussian vào mảng ảnh có giá trị pixel trong [0, 255]."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(f"Standard deviation sigma must be finite and >= 0, got: {sigma}")
    raw_array = np.asarray(clean_array)
    if raw_array.dtype == np.bool_:
        raise ValueError("Boolean numpy arrays are not supported as images.")
    clean_float = raw_array.astype(np.float32)
    if clean_float.size == 0:
        raise ValueError("Image array must not be empty.")
    if not np.isfinite(clean_float).all():
        raise ValueError("Image array must contain only finite pixel values.")
    if sigma == 0:
        return np.clip(np.rint(clean_float), 0, 255).astype(np.uint8)

    generator = rng if rng is not None else np.random.default_rng()
    noise = generator.normal(0.0, float(sigma), size=clean_float.shape).astype(np.float32)
    return np.clip(np.rint(clean_float + noise), 0, 255).astype(np.uint8)


def add_gaussian_noise(
    image: ImageInput,
    sigma: float = 25.0,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> ImageInput:
    """Thêm nhiễu Gaussian (AWGN) với độ lệch chuẩn sigma cho ảnh PIL, NumPy hoặc Tensor."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(f"Standard deviation sigma must be finite and >= 0, got: {sigma}")
    generator = _resolve_rng(rng, seed)
    return _apply_to_image(image, lambda f: _gaussian_noise_frame(f, float(sigma), generator))


def add_poisson_noise(
    image: ImageInput,
    peak: float = 30.0,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> ImageInput:
    """Thêm nhiễu Poisson theo mô hình photon-counting; peak thấp hơn tạo nhiễu mạnh hơn."""
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError(f"Poisson peak must be finite and > 0, got: {peak}")
    generator = _resolve_rng(rng, seed)
    return _apply_to_image(image, lambda f: _poisson_noise_frame(f, float(peak), generator))


def add_speckle_noise(
    image: ImageInput,
    sigma: float = 0.1,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> ImageInput:
    """Thêm nhiễu speckle dạng nhân: output = input + input * Gaussian noise."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(f"Speckle sigma must be finite and >= 0, got: {sigma}")
    generator = _resolve_rng(rng, seed)
    return _apply_to_image(image, lambda f: _speckle_noise_frame(f, float(sigma), generator))


def quantize_image(image: ImageInput, levels: int = 16) -> ImageInput:
    """Lượng tử hóa ảnh về số mức cường độ đều nhau, bao gồm 0 và 255."""
    if (
        isinstance(levels, bool)
        or not isinstance(levels, (int, np.integer))
        or levels < 2
    ):
        raise ValueError(f"levels must be an integer >= 2, got: {levels!r}")
    return _apply_to_image(image, lambda f: _quantization_frame(f, int(levels)))


def add_gaussian_blur(
    image: ImageInput,
    kernel_size: int = 5,
    sigma: float | None = None,
) -> ImageInput:
    """Làm mờ ảnh bằng bộ lọc Gaussian 2D kích thước lẻ kernel_size x kernel_size."""
    k_size = _check_odd_kernel(kernel_size)
    if sigma is not None and (not np.isfinite(sigma) or sigma <= 0):
        raise ValueError(f"Blur sigma must be finite and > 0, got: {sigma}")
    return _apply_to_image(image, lambda f: _gaussian_blur_frame(f, k_size, sigma))


def add_motion_blur(
    image: ImageInput,
    kernel_size: int = 9,
    angle: float | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> ImageInput:
    """Tạo mờ chuyển động theo góc angle (độ) với kernel kích thước kernel_size."""
    k_size = _check_odd_kernel(kernel_size)
    if angle is not None and not np.isfinite(angle):
        raise ValueError(f"Motion blur angle must be finite, got: {angle}")
    generator = _resolve_rng(rng, seed)
    return _apply_to_image(image, lambda f: _motion_blur_frame(f, k_size, angle, generator))


def apply_degradation(
    image: ImageInput,
    mode: str = "gaussian",
    sigma: float | None = None,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    **kwargs: Any,
) -> ImageInput:
    """
    Hàm gọi chung cho các kiểu làm nhiễu và biến dạng ảnh.

    Các mode hỗ trợ: clean/none, gaussian/awgn, poisson, speckle,
    quantization, blur/gaussian_blur, motion_blur và combined. Mode combined
    chọn ngẫu nhiên 3 đến 6 degradation khác nhau cho mỗi ảnh.
    """
    if not isinstance(mode, str):
        raise ValueError(f"mode must be a string, got: {type(mode).__name__}")
    normalized_mode = mode.strip().lower()
    generator = _resolve_rng(rng, seed)

    if normalized_mode in {"clean", "none"}:
        if kwargs:
            raise TypeError(
                f"Unexpected keyword arguments for mode={normalized_mode!r}: "
                f"{', '.join(sorted(kwargs))}"
            )
        return _apply_to_image(image, lambda f: f.copy())
    if normalized_mode in {"gaussian", "awgn"}:
        return add_gaussian_noise(image, sigma=25.0 if sigma is None else sigma, rng=generator, **kwargs)
    if normalized_mode == "poisson":
        if sigma is not None:
            raise TypeError("Use 'peak' instead of 'sigma' for Poisson noise.")
        return add_poisson_noise(image, rng=generator, **kwargs)
    if normalized_mode == "speckle":
        return add_speckle_noise(image, sigma=0.1 if sigma is None else sigma, rng=generator, **kwargs)
    if normalized_mode == "quantization":
        if sigma is not None:
            raise TypeError("'sigma' is not used for quantization.")
        return quantize_image(image, **kwargs)
    if normalized_mode in {"blur", "gaussian_blur"}:
        return add_gaussian_blur(image, sigma=sigma, **kwargs)
    if normalized_mode == "motion_blur":
        return add_motion_blur(image, rng=generator, **kwargs)

    if normalized_mode == "combined":
        sigma_range = _check_range(kwargs.pop("sigma_range", (15.0, 50.0)), "sigma_range", low_min=0.0)
        poisson_peak_range = _check_range(
            kwargs.pop("poisson_peak_range", (20.0, 80.0)),
            "poisson_peak_range",
            low_min=0.01,
        )
        speckle_sigma_range = _check_range(
            kwargs.pop("speckle_sigma_range", (0.03, 0.15)),
            "speckle_sigma_range",
            low_min=0.0,
        )
        quantization_levels_range = _check_range(
            kwargs.pop("quantization_levels_range", (8, 32)),
            "quantization_levels_range",
            low_min=2,
            integer=True,
        )
        gaussian_blur_kernel_size = _check_odd_kernel(
            kwargs.pop("gaussian_blur_kernel_size", 3)
        )
        gaussian_blur_sigma = kwargs.pop("gaussian_blur_sigma", None)
        if gaussian_blur_sigma is not None and (
            not np.isfinite(gaussian_blur_sigma) or gaussian_blur_sigma <= 0
        ):
            raise ValueError(
                "gaussian_blur_sigma must be finite and > 0 when provided."
            )
        motion_blur_kernel_size = _check_odd_kernel(
            kwargs.pop("motion_blur_kernel_size", 5)
        )
        motion_blur_angle = kwargs.pop("motion_blur_angle", None)
        if motion_blur_angle is not None and not np.isfinite(motion_blur_angle):
            raise ValueError("motion_blur_angle must be finite when provided.")
        if kwargs:
            raise TypeError(
                f"Unexpected keyword arguments for mode='combined': {', '.join(sorted(kwargs))}"
            )
        if sigma is not None and (not np.isfinite(sigma) or sigma < 0):
            raise ValueError(f"Standard deviation sigma must be finite and >= 0, got: {sigma}")

        degradation_modes = (
            "gaussian",
            "poisson",
            "speckle",
            "gaussian_blur",
            "motion_blur",
            "quantization",
        )

        def _combined_frame(frame: np.ndarray) -> np.ndarray:
            current = frame.copy()
            mode_count = int(generator.integers(3, len(degradation_modes) + 1))
            selected_modes = generator.choice(degradation_modes, size=mode_count, replace=False)

            for selected_mode in selected_modes:
                if selected_mode == "gaussian":
                    eff_sigma = float(generator.uniform(*sigma_range)) if sigma is None else float(sigma)
                    current = _gaussian_noise_frame(current, eff_sigma, generator)
                elif selected_mode == "poisson":
                    peak = float(generator.uniform(*poisson_peak_range))
                    current = _poisson_noise_frame(current, peak, generator)
                elif selected_mode == "speckle":
                    speckle_sigma = float(generator.uniform(*speckle_sigma_range))
                    current = _speckle_noise_frame(current, speckle_sigma, generator)
                elif selected_mode == "gaussian_blur":
                    current = _gaussian_blur_frame(
                        current,
                        kernel_size=gaussian_blur_kernel_size,
                        sigma=gaussian_blur_sigma,
                    )
                elif selected_mode == "motion_blur":
                    current = _motion_blur_frame(
                        current,
                        kernel_size=motion_blur_kernel_size,
                        angle=motion_blur_angle,
                        generator=generator,
                    )
                else:
                    levels = int(generator.integers(
                        quantization_levels_range[0],
                        quantization_levels_range[1] + 1,
                    ))
                    current = _quantization_frame(current, levels)
            return current

        return _apply_to_image(image, _combined_frame)

    raise ValueError(
        f"Unsupported degradation mode {mode!r}. "
        f"Expected one of: {', '.join(SUPPORTED_DEGRADATION_MODES)}."
    )


def _format_level_label(level: float) -> str:
    return str(int(level)) if level.is_integer() else f"{level:g}"


def _parse_noise_level(
    noise_level: int | float | str,
) -> tuple[str, float | None, str]:
    if isinstance(noise_level, str):
        cleaned = noise_level.strip().rstrip(".").lower()
        if cleaned == "random":
            return "random", None, "random"
        try:
            value = float(cleaned)
        except ValueError as error:
            raise ValueError(
                f"noise_level must be a number >= 0 or 'random', got: {noise_level!r}"
            ) from error
    else:
        value = float(noise_level)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"noise_level (sigma) must be finite and >= 0, got: {value}")
    return "fixed", value, _format_level_label(value)


def _to_project_path_str(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def read_image_list_from_captions(
    captions_path: str | Path = CAPTIONS_PATH,
    images_dir: str | Path = IMAGES_DIR,
) -> list[str]:
    """Trả về tên ảnh duy nhất trong CSV caption và có file thực tế trên đĩa."""
    captions_file = Path(captions_path)
    image_dir = Path(images_dir)
    if not captions_file.is_file():
        raise FileNotFoundError(f"Captions file not found: {captions_file}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Clean images directory not found: {image_dir}")

    names: list[str] = []
    seen: set[str] = set()
    with captions_file.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or "image" not in reader.fieldnames:
            raise ValueError(f"File {captions_file} is missing the 'image' column.")
        for row in reader:
            name = (row.get("image") or "").strip()
            if name and name not in seen:
                seen.add(name)
                names.append(name)

    existing = [name for name in names if (image_dir / name).is_file()]
    missing_count = len(names) - len(existing)
    if missing_count:
        print(
            f"Warning: {missing_count}/{len(names)} images are missing from "
            f"{image_dir}; processing {len(existing)} available images.",
            flush=True,
        )
    if not existing:
        raise RuntimeError(
            f"No valid images found in {image_dir} matching {captions_file}."
        )
    return existing


def generate_noisy_image(
    clean_image_path: str | Path,
    output_image_path: str | Path,
    sigma: float,
    rng: np.random.Generator | None = None,
    jpeg_quality: int = 95,
    resize_size: tuple[int, int] | None = None,
) -> Path:
    """Tạo và lưu một ảnh nhiễu, có thể đổi kích thước ảnh trước khi thêm nhiễu."""
    source = Path(clean_image_path)
    destination = Path(output_image_path)
    if not source.is_file():
        raise FileNotFoundError(f"Clean image not found: {source}")
    if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension: {source.suffix}")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 1 and 100.")
    if resize_size is not None and (
        len(resize_size) != 2 or any(size < 1 for size in resize_size)
    ):
        raise ValueError("resize_size must contain two positive dimensions.")

    with Image.open(source) as image:
        rgb_image = image.convert("RGB")
        if resize_size is not None:
            rgb_image = rgb_image.resize(resize_size, Image.Resampling.BILINEAR)
        clean_array = np.asarray(rgb_image)
    noisy_image = Image.fromarray(add_awgn_to_array(clean_array, sigma, rng), mode="RGB")

    destination.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = (
        {"quality": jpeg_quality, "subsampling": 0}
        if destination.suffix.lower() in {".jpg", ".jpeg"}
        else {}
    )
    noisy_image.save(destination, **save_kwargs)
    return destination


def _sync_file_to_default_dir(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _write_noise_map(
    map_path: Path,
    rows: list[dict[str, str]],
    append: bool = False,
) -> None:
    map_path.parent.mkdir(parents=True, exist_ok=True)
    merged: list[dict[str, str]] = []
    if append and map_path.is_file():
        with map_path.open("r", encoding="utf-8-sig", newline="") as file:
            for existing in csv.DictReader(file):
                merged.append(
                    {field: existing.get(field, "") or "" for field in MAP_FIELDNAMES}
                )

    by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in merged + rows:
        key = (row["image"], row["noise_mode"], row["noisy_path"])
        by_key[key] = row

    with map_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=MAP_FIELDNAMES, quoting=csv.QUOTE_ALL
        )
        writer.writeheader()
        writer.writerows(by_key.values())


def _process_single_image(
    image_name: str,
    images_dir: Path,
    output_dir: Path,
    noise_mode: str,
    fixed_sigma: float | None,
    random_range: tuple[float, float],
    rng: np.random.Generator,
    resize_size: tuple[int, int] | None,
    jpeg_quality: int,
    sync_default_dir: bool,
    degradation_mode: str,
    degradation_kwargs: dict[str, Any],
) -> dict[str, str]:
    clean_path = images_dir / image_name
    noisy_path = output_dir / image_name
    if degradation_mode in {"gaussian", "awgn"}:
        if noise_mode == "random":
            sigma = float(rng.uniform(*random_range))
        else:
            if fixed_sigma is None:
                raise RuntimeError("Fixed noise mode requires a sigma value.")
            sigma = fixed_sigma

        generate_noisy_image(
            clean_path,
            noisy_path,
            sigma=sigma,
            rng=rng,
            jpeg_quality=jpeg_quality,
            resize_size=resize_size,
        )
    else:
        sigma = fixed_sigma if degradation_mode == "combined" and noise_mode == "fixed" else None
        if not clean_path.is_file():
            raise FileNotFoundError(f"Clean image not found: {clean_path}")
        if clean_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {clean_path.suffix}")
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be between 1 and 100.")
        if resize_size is not None and (
            len(resize_size) != 2 or any(size < 1 for size in resize_size)
        ):
            raise ValueError("resize_size must contain two positive dimensions.")

        with Image.open(clean_path) as image:
            rgb_image = image.convert("RGB")
            if resize_size is not None:
                rgb_image = rgb_image.resize(resize_size, Image.Resampling.BILINEAR)
            noisy_image = apply_degradation(
                rgb_image,
                mode=degradation_mode,
                sigma=sigma,
                rng=rng,
                **degradation_kwargs,
            )
        noisy_image.save(
            noisy_path,
            **(
                {"quality": jpeg_quality, "subsampling": 0}
                if noisy_path.suffix.lower() in {".jpg", ".jpeg"}
                else {}
            ),
        )

    if sync_default_dir and output_dir.resolve() != NOISY_IMAGES_DIR.resolve():
        _sync_file_to_default_dir(noisy_path, NOISY_IMAGES_DIR / image_name)

    return {
        "image": image_name,
        "clean_path": _to_project_path_str(clean_path),
        "noisy_path": _to_project_path_str(noisy_path),
        "sigma": (
            f"{sigma:.4f}" if noise_mode == "random" and sigma is not None
            else _format_level_label(sigma) if sigma is not None
            else "random" if noise_mode == "random"
            else ""
        ),
        "noise_mode": noise_mode,
    }


def generate_noisy_dataset(
    captions_csv: str | Path = CAPTIONS_PATH,
    clean_images_dir: str | Path = IMAGES_DIR,
    noise_level: int | float | str = 25,
    seed: int = 42,
    *,
    captions_path: str | Path | None = None,
    images_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    map_path: str | Path | None = None,
    random_range: tuple[float, float] = DEFAULT_RANDOM_RANGE,
    degradation_mode: str = "gaussian",
    degradation_kwargs: dict[str, Any] | None = None,
    sync_default_dir: bool = False,
    append_map: bool = False,
    log_every: int = 100,
    noiseL: int | float | str | None = None,
    num_workers: int = 1,
    resize_size: tuple[int, int] | None = None,
    jpeg_quality: int = 95,
) -> Path:
    """Tạo các bản ảnh nhiễu và trả về thư mục ảnh (API được main.py sử dụng)."""
    effective_level = noiseL if noiseL is not None else noise_level
    mode, fixed_sigma, suffix = _parse_noise_level(effective_level)
    if not isinstance(degradation_mode, str):
        raise ValueError("degradation_mode must be a string.")
    normalized_degradation_mode = degradation_mode.strip().lower()
    if normalized_degradation_mode not in SUPPORTED_DEGRADATION_MODES:
        raise ValueError(
            f"Unsupported degradation_mode {degradation_mode!r}. "
            f"Expected one of: {', '.join(SUPPORTED_DEGRADATION_MODES)}."
        )
    effective_degradation_kwargs = dict(degradation_kwargs or {})
    low_sigma, high_sigma = random_range
    if (
        not np.isfinite(low_sigma)
        or not np.isfinite(high_sigma)
        or low_sigma < 0
        or high_sigma < low_sigma
    ):
        raise ValueError(f"Invalid random_range: {random_range}")
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got: {num_workers}")
    if log_every < 0:
        raise ValueError("log_every must be >= 0.")

    source_csv = Path(captions_path or captions_csv)
    source_images = Path(images_dir or clean_images_dir)
    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else PROCESSED_DATA_DIR / (
            f"NoisyImages_sigma{suffix}"
            if normalized_degradation_mode in {"gaussian", "awgn"}
            else f"NoisyImages_{normalized_degradation_mode}_{suffix}"
        )
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    if sync_default_dir:
        NOISY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    image_names = read_image_list_from_captions(source_csv, source_images)
    total = len(image_names)
    print(
        f"[NoiseGenerator] Starting noisy dataset generation: "
        f"degradation={normalized_degradation_mode}, level={mode}, "
        f"sigma={suffix}, images={total}, workers={num_workers}, output={target_dir}",
        flush=True,
    )
    rows: list[dict[str, str]] = []
    if num_workers == 1:
        rng = np.random.default_rng(seed)
        for index, image_name in enumerate(image_names, start=1):
            rows.append(
                _process_single_image(
                    image_name,
                    source_images,
                    target_dir,
                    mode,
                    fixed_sigma,
                    random_range,
                    rng,
                    resize_size,
                    jpeg_quality,
                    sync_default_dir,
                    normalized_degradation_mode,
                    effective_degradation_kwargs,
                )
            )
            if log_every and (index % log_every == 0 or index == total):
                print(f"[NoiseGenerator] Progress: {index}/{total} images", flush=True)
    else:
        seeds = np.random.SeedSequence(seed).spawn(total)

        def process(task: tuple[str, np.random.SeedSequence]) -> dict[str, str]:
            image_name, child_seed = task
            return _process_single_image(
                image_name,
                source_images,
                target_dir,
                mode,
                fixed_sigma,
                random_range,
                np.random.default_rng(child_seed),
                resize_size,
                jpeg_quality,
                sync_default_dir,
                normalized_degradation_mode,
                effective_degradation_kwargs,
            )

        tasks = zip(image_names, seeds)
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            for index, row in enumerate(executor.map(process, tasks), start=1):
                rows.append(row)
                if log_every and (index % log_every == 0 or index == total):
                    print(f"[NoiseGenerator] Progress: {index}/{total} images", flush=True)

    csv_map_path = (
        Path(map_path)
        if map_path is not None
        else (
            get_noisy_image_map_path(suffix)
            if normalized_degradation_mode in {"gaussian", "awgn"}
            else PROCESSED_DATA_DIR
            / f"noisy_image_map_{normalized_degradation_mode}_{suffix}.csv"
        )
    )
    _write_noise_map(csv_map_path, rows, append=append_map)
    print(
        f"[NoiseGenerator] Generated {len(rows)} noisy images in: {target_dir}; "
        f"mapping CSV: {csv_map_path}",
        flush=True,
    )
    return target_dir
