from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)

INTERPS = (cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA, cv2.INTER_LANCZOS4)


def jpeg_recompress(img_bgr: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return img_bgr
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return dec if dec is not None else img_bgr


def apply_eval_condition(img_bgr: np.ndarray, condition: str) -> np.ndarray:
    if condition == "clean":
        return img_bgr
    if condition == "jpeg60":
        return jpeg_recompress(img_bgr, 60)
    if condition == "resize75_q60":
        h, w = img_bgr.shape[:2]
        small = cv2.resize(img_bgr, (int(round(w * 0.75)), int(round(h * 0.75))), interpolation=cv2.INTER_CUBIC)
        back = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        return jpeg_recompress(back, 60)
    raise ValueError(f"Unknown eval condition: {condition}")


def random_resized_crop_cv(img: np.ndarray, out_size: int, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    area = h * w
    for _ in range(10):
        target_area = rng.uniform(0.75, 1.0) * area
        ratio = rng.uniform(0.9, 1.1)
        nw = int(round(np.sqrt(target_area * ratio)))
        nh = int(round(np.sqrt(target_area / ratio)))
        if 0 < nw <= w and 0 < nh <= h:
            y0 = int(rng.integers(0, h - nh + 1))
            x0 = int(rng.integers(0, w - nw + 1))
            crop = img[y0:y0 + nh, x0:x0 + nw]
            interp = INTERPS[int(rng.integers(0, len(INTERPS)))]
            return cv2.resize(crop, (out_size, out_size), interpolation=interp)
    return cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_CUBIC)


class ImageForensicDataset(Dataset):
    def __init__(
        self,
        df,
        mode: str = "train",
        aug: str = "antishortcut",
        condition: str = "clean",
        size: int = 512,
        ae_dirs=None,
        ae_prob: float = 0.0,
    ):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(np.float32).tolist()
        self.clusters = df["cluster"].astype(int).tolist()
        self.image_ids = df["image_id"].tolist()
        self.mode = mode
        self.aug = aug
        self.condition = condition
        self.size = size
        self.ae_prob = float(ae_prob)
        self.ae_pools = []
        if mode == "train" and self.ae_prob > 0.0 and ae_dirs:
            train_real_ids = set(df.loc[df["label"] == 0, "image_id"].tolist())
            for d in ae_dirs:
                files = sorted(str(p) for p in Path(d).glob("*.png") if p.name in train_real_ids)
                if not files:
                    raise RuntimeError(f"No PNG reconstructions found in {d} matching train real IDs")
                self.ae_pools.append(files)
            print(f"  AE hard-neg pools loaded: {[len(p) for p in self.ae_pools]} (ae_prob={self.ae_prob})", flush=True)

    def __len__(self) -> int:
        return len(self.paths)

    def _augment_clean(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
        if rng.random() < 0.15:
            img = np.ascontiguousarray(img[::-1, :])
        if img.shape[0] != self.size or img.shape[1] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        return img

    def _augment_native_jpeg(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Preserve 100% native 512x512 pixel geometry: flips/rot90 + JPEG Q45-95 only."""
        if rng.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
        if rng.random() < 0.25:
            k = int(rng.integers(1, 4))
            img = np.ascontiguousarray(np.rot90(img, k))
        if img.shape[0] != self.size or img.shape[1] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        if rng.random() < 0.50:
            q = int(rng.integers(45, 96))
            img = jpeg_recompress(img, q)
        return img

    def _augment_native_mild(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Gentle anti-resampling augmentation: mild 0.75-0.95 roundtrip resize + JPEG Q50-95, no blur/crop/dropout."""
        if rng.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
        if rng.random() < 0.15:
            k = int(rng.integers(1, 4))
            img = np.ascontiguousarray(np.rot90(img, k))
        if img.shape[0] != self.size or img.shape[1] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        if rng.random() < 0.40:
            factor = float(rng.uniform(0.75, 0.95))
            s = max(64, int(round(self.size * factor)))
            dn_interps = (cv2.INTER_CUBIC, cv2.INTER_LANCZOS4, cv2.INTER_AREA)
            up_interps = (cv2.INTER_CUBIC, cv2.INTER_LANCZOS4)
            dn_i = dn_interps[int(rng.integers(0, len(dn_interps)))]
            up_i = up_interps[int(rng.integers(0, len(up_interps)))]
            img = cv2.resize(img, (s, s), interpolation=dn_i)
            img = cv2.resize(img, (self.size, self.size), interpolation=up_i)
        if rng.random() < 0.45:
            q = int(rng.integers(50, 96))
            img = jpeg_recompress(img, q)
        return img

    def _augment_antishortcut(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
        if rng.random() < 0.25:
            k = int(rng.integers(1, 4))
            img = np.ascontiguousarray(np.rot90(img, k))

        if rng.random() < 0.40:
            img = random_resized_crop_cv(img, self.size, rng)
        elif img.shape[0] != self.size or img.shape[1] != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_CUBIC)

        if rng.random() < 0.40:
            factor = float(rng.uniform(0.60, 0.95))
            interp1 = INTERPS[int(rng.integers(0, len(INTERPS)))]
            interp2 = INTERPS[int(rng.integers(0, len(INTERPS)))]
            s = max(32, int(round(self.size * factor)))
            img = cv2.resize(img, (s, s), interpolation=interp1)
            img = cv2.resize(img, (self.size, self.size), interpolation=interp2)

        if rng.random() < 0.20:
            ksize = int(rng.choice([3, 5]))
            sigma = float(rng.uniform(0.3, 1.2))
            img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma)

        if rng.random() < 0.65:
            q = int(rng.integers(35, 96))
            img = jpeg_recompress(img, q)

        if rng.random() < 0.30:
            alpha = float(rng.uniform(0.9, 1.1))
            beta = float(rng.uniform(-0.1, 0.1) * 255.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return img

    def __getitem__(self, idx: int):
        label = self.labels[idx]
        if self.mode == "train":
            rng = np.random.default_rng()
            img_path = self.paths[idx]
            if label >= 0.5 and self.ae_pools and rng.random() < self.ae_prob:
                pool = self.ae_pools[int(rng.integers(0, len(self.ae_pools)))]
                img_path = pool[int(rng.integers(0, len(pool)))]
            img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError(f"Failed to read {img_path}")
            if self.aug == "clean":
                img_bgr = self._augment_clean(img_bgr, rng)
            elif self.aug == "native_jpeg":
                img_bgr = self._augment_native_jpeg(img_bgr, rng)
            elif self.aug == "native_mild":
                img_bgr = self._augment_native_mild(img_bgr, rng)
            elif self.aug == "antishortcut":
                img_bgr = self._augment_antishortcut(img_bgr, rng)
            else:
                raise ValueError(f"Unknown aug: {self.aug}")
        else:
            img_bgr = cv2.imread(self.paths[idx], cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError(f"Failed to read {self.paths[idx]}")
            img_bgr = apply_eval_condition(img_bgr, self.condition)
            if img_bgr.shape[0] != self.size or img_bgr.shape[1] != self.size:
                img_bgr = cv2.resize(img_bgr, (self.size, self.size), interpolation=cv2.INTER_CUBIC)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div_(255.0)
        return tensor, label, self.clusters[idx], self.image_ids[idx]
