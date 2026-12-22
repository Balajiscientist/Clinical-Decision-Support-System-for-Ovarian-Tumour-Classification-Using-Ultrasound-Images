# -*- coding: utf-8 -*-

# ========== Flask & Web ==========
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session, make_response

# ========== Database ==========
import mysql.connector

# ========== System & Utilities ==========
import os
import io
import uuid
import base64
import traceback
import json
import sys
import threading
import tempfile
import math
from werkzeug.utils import secure_filename

# ========== Data Science & ML ==========
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ========== Deep Learning ==========
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import segmentation_models_pytorch as smp
from PIL import Image

app = Flask(__name__)
app.secret_key = 'admin'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Working folder for prediction uploads/outputs. The project folder path can be very long on Windows
# (>260 chars once a filename is added), which makes file.save()/cv2 fail with "No such file or directory".
# The system temp folder has a short path, so we use it for the temporary files instead.
WORK_DIR = os.path.join(tempfile.gettempdir(), 'ovadss_uploads')
os.makedirs(WORK_DIR, exist_ok=True)

# -------------------- Database connection (optional) --------------------
mydb = None
mycursor = None
try:
    mydb = mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        port="3306",
        database="Multilabel_Remote"
    )
    mycursor = mydb.cursor()
except mysql.connector.Error as e:
    print(f"DB connection failed: {e}. App running without DB features.")

def executionquery(query, values):
    if mycursor is None:
        print("DB not available.")
        return
    try:
        mycursor.execute(query, values)
        mydb.commit()
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()

def retrivequery1(query, values):
    if mycursor is None:
        return []
    try:
        mycursor.execute(query, values)
        data = mycursor.fetchall()
        return data
    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
        return []

# ============================================================
# PREDICTION MODULE (integrated directly)
# Mirrors the notebook pipeline:
#   upload -> preprocess (256x256) -> U-Net++ (ResNet34) -> mask cleaning
#   -> ROI extraction -> EfficientNetV2-M classifier -> Grad-CAM
#   -> LGEV (heatmap vs lesion alignment check + manual-review warnings)
# ============================================================

# ---------- CONFIG ----------
UNET_CKPT = "unetpp_best.pth"              # saved by the notebook (U-Net++)
CLS_CKPT = "efficientnetv2_best.pth"       # saved by the notebook (EfficientNetV2-M)
LGEV_CFG_PATH = "lgev_config.json"         # optional: thresholds calibrated by the LGEV notebook (Step 9d)

IMG = 256                                  # notebook image size (segmentation + classification)
SEG_ENCODER = "resnet34"                   # U-Net++ encoder
CLS_BACKBONE = "tf_efficientnetv2_m"       # classification backbone
MIN_LESION_FRAC = 0.005                    # below this fraction -> "no lesion detected" -> use original image
ROI_MARGIN = 0.15                          # context margin around the lesion when cropping the ROI

# Class names in the notebook's label order (MMOTU convention)
CLASS_NAMES = [
    "Chocolate cyst (CC)",
    "Serous cystadenoma (SC)",
    "Teratoma (T)",
    "Theca cell tumor (TCT)",
    "Simple cyst (SCH)",
    "Normal ovary (NO)",
    "Mucinous cystadenoma (MC)",
    "High-grade serous carcinoma (HGSC)"
]
NUM_CLASSES = len(CLASS_NAMES)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Overlay color for the predicted lesion mask (RGB, as in the notebook's mask_overlay)
MASK_COLOR_RGB = (255, 0, 0)               # red


# ---------- Preprocessing helpers (from notebook) ----------
def read_rgb(p):
    # np.fromfile + imdecode (instead of cv2.imread) so long / non-ASCII Windows paths work
    try:
        im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        im = None
    if im is None:
        return None
    return cv2.cvtColor(cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def normalize(img_uint8):
    """HWC uint8 -> CHW float tensor"""
    x = (img_uint8.astype(np.float32) / 255. - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1))


# ---------- Model builders ----------
def build_unet():
    return smp.UnetPlusPlus(encoder_name=SEG_ENCODER, encoder_weights=None, in_channels=3, classes=1)


def build_cls():
    return timm.create_model(CLS_BACKBONE, pretrained=False, num_classes=NUM_CLASSES,
                             drop_rate=0.25, drop_path_rate=0.20)


# ---------- Grad-CAM (from notebook) ----------
class GradCAM:
    # Hooks the last conv block output (after conv_head+BN+act in timm EfficientNetV2).
    # The heatmap is a model explanation, NOT proof of clinical correctness.
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._fwd)

    def _fwd(self, m, i, o):
        self.acts = o.detach()
        o.register_hook(lambda g: setattr(self, "grads", g.detach()))

    def __call__(self, x, cls=None):
        self.model.eval()
        self.model.zero_grad()
        with torch.enable_grad():
            logits = self.model(x.requires_grad_(True))
            cls = int(logits.argmax(1)) if cls is None else cls
            logits[0, cls].backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG, IMG), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8), cls, F.softmax(logits.detach(), 1)[0].cpu().numpy()


# ---------- Lazy model loading (loaded once, reused across requests) ----------
_MODELS = {}
_MODEL_LOCK = threading.Lock()


def get_models():
    with _MODEL_LOCK:
        if not _MODELS:
            unet = build_unet().to(DEVICE)
            unet.load_state_dict(torch.load(UNET_CKPT, map_location=DEVICE, weights_only=True))
            unet.eval()

            clf = build_cls().to(DEVICE)
            clf.load_state_dict(torch.load(CLS_CKPT, map_location=DEVICE, weights_only=True))
            clf.eval()

            # Target layer for EfficientNetV2 (works for both _s and _m)
            cam_layer = clf.bn2 if hasattr(clf, "bn2") else getattr(clf, "conv_head", None)
            if cam_layer is None:
                for m in reversed(list(clf.modules())):
                    if isinstance(m, nn.Conv2d):
                        cam_layer = m
                        break
            _MODELS.update(unet=unet, clf=clf, gradcam=GradCAM(clf, cam_layer))
        return _MODELS


# ---------- Segmentation / ROI helpers (from notebook) ----------
@torch.no_grad()
def predict_masks(model, imgs, thr=0.5):
    model.eval()
    out = []
    for i in range(0, len(imgs), 32):
        xb = torch.stack([normalize(im) for im in imgs[i:i + 32]]).to(DEVICE)
        with torch.autocast(DEVICE, enabled=USE_AMP):
            lg = model(xb)
        out.append((torch.sigmoid(lg.float()) > thr).squeeze(1).cpu().numpy().astype(np.uint8))
    return np.concatenate(out)


def clean_mask(m):
    # keep connected components of at least 10% of the largest one (removes speckle)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1:
        return m
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= 0.1 * areas.max()]
    return np.isin(lab, keep).astype(np.uint8)


def extract_roi(img, mask):
    # returns (roi image IMGxIMG, lesion_found)
    mask = clean_mask(mask)
    if mask.sum() < MIN_LESION_FRAC * mask.size:
        return img, False                       # no lesion detected -> original image
    ys, xs = np.where(mask > 0)
    h, w = mask.shape
    py = int((ys.max() - ys.min()) * ROI_MARGIN) + 2
    px = int((xs.max() - xs.min()) * ROI_MARGIN) + 2
    y0 = max(ys.min() - py, 0)
    y1 = min(ys.max() + py + 1, h)
    x0 = max(xs.min() - px, 0)
    x1 = min(xs.max() + px + 1, w)
    return cv2.resize(img[y0:y1, x0:x1], (IMG, IMG), interpolation=cv2.INTER_AREA), True


def overlay_heatmap(img, cam, alpha=0.4):
    hm = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return (alpha * hm + (1 - alpha) * img).astype(np.uint8), hm


def mask_overlay(img, mask):
    ov = img.copy()
    ov[mask > 0] = (0.6 * ov[mask > 0] + 0.4 * np.array(MASK_COLOR_RGB)).astype(np.uint8)
    return ov


# ============================================================
# LGEV: Lesion-Guided Explainability Verification (from the LGEV notebook)
# Checks whether the Grad-CAM heatmap lies on the segmented lesion and raises
# manual-review warnings. A triage aid for explanation quality, NOT clinical proof.
# ============================================================

# Provisional defaults. If lgev_config.json (written by the notebook, Step 9d) exists, it overrides these.
LGEV_DEFAULTS = dict(
    cam_thr=0.50,       # heatmap binarisation threshold (fraction of the peak)
    lar_min=0.60,       # below -> "too much activation outside the lesion"
    dice_min=0.40,      # below -> "heatmap and lesion barely overlap"
    conf_min=0.50,      # below -> low classifier confidence
    pg_tol=0,           # pointing-game tolerance in pixels
)


def load_lgev_cfg():
    cfg = dict(LGEV_DEFAULTS)
    try:
        if os.path.exists(LGEV_CFG_PATH):
            with open(LGEV_CFG_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            cfg.update({k: v for k, v in loaded.items() if k in LGEV_DEFAULTS})
            print(f"LGEV thresholds loaded from {LGEV_CFG_PATH}: {cfg}")
        else:
            print(f"{LGEV_CFG_PATH} not found - using default LGEV thresholds: {cfg}")
    except Exception as e:
        print(f"Could not read {LGEV_CFG_PATH} ({e}) - using default LGEV thresholds.")
    return cfg


LGEV_CFG = load_lgev_cfg()


def extract_roi_bbox(img, mask, img_size=IMG, margin=ROI_MARGIN, min_lesion_frac=MIN_LESION_FRAC):
    """
    Same ROI logic as extract_roi(), but also returns the crop box.
    Returns (roi_img, lesion_found, bbox) with bbox = (y0, y1, x0, x1) in the original frame.
    If no lesion is found the whole image is the ROI and bbox is the full frame.
    """
    h, w = mask.shape
    mask = clean_mask(mask)
    if mask.sum() < min_lesion_frac * mask.size:
        return img, False, (0, h, 0, w)
    ys, xs = np.where(mask > 0)
    py = int((ys.max() - ys.min()) * margin) + 2
    px = int((xs.max() - xs.min()) * margin) + 2
    y0 = max(ys.min() - py, 0)
    y1 = min(ys.max() + py + 1, h)
    x0 = max(xs.min() - px, 0)
    x1 = min(xs.max() + px + 1, w)
    roi = cv2.resize(img[y0:y1, x0:x1], (img_size, img_size), interpolation=cv2.INTER_AREA)
    return roi, True, (int(y0), int(y1), int(x0), int(x1))


def map_cam_to_original(cam_roi, bbox, out_hw=(IMG, IMG)):
    """Put an ROI-frame heatmap back into the original image frame (inverse of crop + resize)."""
    y0, y1, x0, x1 = bbox
    h, w = y1 - y0, x1 - x0
    if h <= 0 or w <= 0:
        raise ValueError(f"empty bbox {bbox}")
    small = cv2.resize(cam_roi.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    full = np.zeros(out_hw, dtype=np.float32)
    full[y0:y1, x0:x1] = small
    mx = full.max()
    return full / mx if mx > 0 else full


def baseline_cam_roi(kind, size=IMG, sigma_frac=0.30):
    """Reference heatmaps: 'uniform' (constant) and 'centre' (Gaussian at ROI centre)."""
    if kind == "uniform":
        return np.ones((size, size), np.float32)
    if kind == "centre":
        c = (size - 1) / 2.0
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        s_ = sigma_frac * size
        g = np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2 * s_ * s_))
        return (g / g.max()).astype(np.float32)
    raise ValueError(kind)


_NAN_METRICS = dict(iou=np.nan, dice=np.nan, lar=np.nan, oar=np.nan, lar_lift=np.nan,
                    pointing_hit=np.nan, heat_frac=np.nan)


def lgev_metrics(cam_full, mask, cam_thr=0.50, pg_tol=0):
    """
    Heatmap IoU / Dice, LAR (Lesion Activation Ratio), OAR (= 1 - LAR), LAR lift and Pointing game.
    Returns NaN metrics + mask_empty=True if the mask is empty or the heatmap is all zero.
    """
    m = np.asarray(mask) > 0
    cam = np.asarray(cam_full, dtype=np.float64)
    out = dict(lesion_frac=float(m.mean()), mask_empty=False)
    total = cam.sum()
    if m.sum() == 0 or total <= 0:
        out.update(_NAN_METRICS)
        out["mask_empty"] = True
        return out

    hb = cam >= cam_thr * cam.max()
    inter = float((hb & m).sum())
    union = float((hb | m).sum())
    lar = float((cam * m).sum() / total)

    if pg_tol > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pg_tol + 1, 2 * pg_tol + 1))
        m_pg = cv2.dilate(m.astype(np.uint8), k) > 0
    else:
        m_pg = m
    # With tied maxima (uniform map) the expected hit rate of a random pick is used.
    top = cam >= cam.max() - 1e-9
    n_top = int(top.sum())
    pg_val = float((top & m_pg).sum() / n_top)
    ty, tx = np.where(top)
    py, px = int(round(ty.mean())), int(round(tx.mean()))

    out.update(
        iou=inter / union,
        dice=2 * inter / (hb.sum() + m.sum()),
        lar=lar,
        oar=1.0 - lar,
        lar_lift=lar / out["lesion_frac"],
        pointing_hit=pg_val,
        heat_frac=float(hb.mean()),
        peak_y=py, peak_x=px,
    )
    return out


def alignment_status(m, lesion_found, confidence=None, cfg=None):
    """
    Level: 'high' (0 flags) | 'moderate' (1 flag) | 'low' (>= 2 flags) | 'unverifiable'
    A flag is raised when LAR < lar_min, Dice < dice_min, or the pointing-game peak misses the lesion.
    review_required = level in {low, unverifiable} OR classifier confidence < conf_min.
    """
    cfg = {**LGEV_DEFAULTS, **(cfg or {})}
    warn = []
    if not lesion_found or m.get("mask_empty", False):
        warn.append("No lesion was segmented, so the heatmap cannot be checked against a lesion "
                    "mask. The classifier used the whole image. Manual review required.")
        level = "unverifiable"
    else:
        flags = 0
        if m["lar"] < cfg["lar_min"]:
            flags += 1
            warn.append(f"Only {m['lar']*100:.0f}% of the heatmap energy lies inside the segmented "
                        f"lesion (threshold {cfg['lar_min']*100:.0f}%).")
        if m["dice"] < cfg["dice_min"]:
            flags += 1
            warn.append(f"Heatmap/lesion overlap is low (Dice {m['dice']:.2f}, "
                        f"threshold {cfg['dice_min']:.2f}).")
        if m["pointing_hit"] < 0.5:
            flags += 1
            warn.append("The most strongly activated point lies outside the segmented lesion.")
        level = "high" if flags == 0 else ("moderate" if flags == 1 else "low")

    low_conf = confidence is not None and confidence < cfg["conf_min"]
    if low_conf:
        warn.append(f"Classifier confidence is low ({confidence*100:.0f}%).")
    review = level in ("low", "unverifiable") or low_conf
    if review:
        warn.append("Manual review by a clinician is recommended before relying on this result.")
    return dict(level=level, review_required=bool(review), warnings=warn)


def _tile(im_rgb, title):
    t = cv2.cvtColor(np.ascontiguousarray(im_rgb), cv2.COLOR_RGB2BGR)
    cv2.putText(t, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    t = cv2.copyMakeBorder(t, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return cv2.cvtColor(t, cv2.COLOR_BGR2RGB)


def render_lgev_figure(img, cam_full, mask, bbox, peak=None):
    """Two tiles: lesion contour + classifier ROI box, and the heatmap in ORIGINAL coordinates."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    a = img.copy()
    cv2.drawContours(a, cnts, -1, (0, 255, 0), 2)
    y0, y1, x0, x1 = bbox
    cv2.rectangle(a, (int(x0), int(y0)), (int(x1) - 1, int(y1) - 1), (255, 255, 255), 1)

    hm = cv2.applyColorMap((np.clip(cam_full, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    b = np.where((cam_full > 0.02)[..., None], (0.45 * hm + 0.55 * img), img).astype(np.uint8)
    cv2.drawContours(b, cnts, -1, (0, 255, 0), 2)
    if peak is not None:
        cv2.drawMarker(b, (int(peak[1]), int(peak[0])), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
    return np.hstack([_tile(a, "Lesion (green) + ROI box"), _tile(b, "Grad-CAM in original frame")])


def _clean_num(v):
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def run_lgev(img, mask, cam_roi, bbox, lesion_found, confidence=None, cfg=None, with_figure=True):
    """
    Everything LGEV needs for one uploaded image. Returns a JSON-safe dict (NaN -> None).
    The figure (if any) is an RGB array under '_figure'.
    """
    cfg = {**LGEV_DEFAULTS, **(cfg or {})}
    if not lesion_found:                      # nothing segmented: do not score against leftover speckle
        mask = np.zeros_like(mask)
    cam_full = map_cam_to_original(cam_roi, bbox, mask.shape)
    m = lgev_metrics(cam_full, mask, cfg["cam_thr"], cfg["pg_tol"])

    # reference values so the clinician can judge the numbers: what would a trivial map score?
    ref = {}
    for kind in ("uniform", "centre"):
        r = lgev_metrics(map_cam_to_original(baseline_cam_roi(kind, cam_roi.shape[0]), bbox, mask.shape),
                         mask, cfg["cam_thr"], cfg["pg_tol"])
        ref[kind + "_lar"] = r["lar"]
        ref[kind + "_dice"] = r["dice"]

    status = alignment_status(m, lesion_found, confidence, cfg)
    out = dict(
        metrics={k: _clean_num(v) for k, v in m.items()},
        reference={k: _clean_num(v) for k, v in ref.items()},
        bbox=[int(v) for v in bbox],
        lesion_found=bool(lesion_found),
        mask_type="predicted",
        thresholds={k: _clean_num(v) for k, v in cfg.items()},
        **status,
    )
    if with_figure:
        out["_figure"] = render_lgev_figure(
            img, cam_full, mask, bbox,
            (m.get("peak_y"), m.get("peak_x")) if not m["mask_empty"] else None)
    return out


# ---------- Output visualization ----------
def create_simple_output(panels, titles, save_path, summary=None):
    """
    Builds the notebook's 6-panel result figure (Original, U-Net++ mask, Segmentation overlay,
    ROI, Grad-CAM heatmap, Grad-CAM overlay) as a 2x3 grid and saves it as a PNG.
    `panels` are RGB uint8 images (gray masks are expanded to 3 channels).
    """
    tiles = []
    for im, t in zip(panels, titles):
        if im.ndim == 2:
            im = np.stack([im * 255] * 3, axis=-1).astype(np.uint8)
        tile = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA)
        tile = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
        cv2.putText(tile, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        tile = cv2.copyMakeBorder(tile, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        tiles.append(tile)
    row1 = np.hstack(tiles[:3])
    row2 = np.hstack(tiles[3:6])
    combined = np.vstack([row1, row2])
    # cv2.imwrite fails *silently* on very long Windows paths (>260 chars) and returns False,
    # so encode in memory and write with Python's open() instead.
    ok, buf = cv2.imencode(".png", combined)
    if not ok:
        raise RuntimeError("Failed to encode result image")
    with open(save_path, "wb") as f:
        f.write(buf.tobytes())
    return combined


# ---------- Prediction function ----------
def run_prediction(image_path):
    """
    Run prediction (U-Net++ -> ROI -> EfficientNetV2 -> Grad-CAM) and return results.
    """
    # Check files exist
    if not os.path.exists(image_path):
        return {"error": f"Image not found: {image_path}"}

    if not os.path.exists(UNET_CKPT):
        return {"error": f"U-Net++ checkpoint not found: {UNET_CKPT}"}

    if not os.path.exists(CLS_CKPT):
        return {"error": f"EfficientNetV2 checkpoint not found: {CLS_CKPT}"}

    try:
        # Load + preprocess image (256x256 RGB, INTER_AREA)
        img = read_rgb(image_path)
        if img is None:
            return {"error": f"Failed to read image: {image_path}"}

        mdl = get_models()
        unet, clf, gradcam = mdl["unet"], mdl["clf"], mdl["gradcam"]

        # ---- Segmentation (U-Net++) ----
        mask = clean_mask(predict_masks(unet, img[None])[0])
        lesion_area = float(mask.mean())          # fraction of image (0-1), native float for jsonify

        # ---- ROI extraction (keeps the crop box so LGEV can map the heatmap back) ----
        roi_img, found, bbox = extract_roi_bbox(img, mask)

        # ---- Classification + Grad-CAM (EfficientNetV2-M) ----
        x = normalize(roi_img)[None].to(DEVICE)
        with _MODEL_LOCK:
            cam, pred_idx, probs = gradcam(x)

        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])
        all_probs = {CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)}

        ov_seg = mask_overlay(img, mask)
        ov_cam, hm = overlay_heatmap(roi_img, cam)

        # ---- LGEV: heatmap <-> lesion alignment + manual-review warnings ----
        lgev = run_lgev(img, mask, cam, bbox, found, confidence=confidence, cfg=LGEV_CFG)
        lgev_fig = lgev.pop("_figure", None)
        lgev_image = None
        if lgev_fig is not None:
            ok, buf = cv2.imencode(".png", cv2.cvtColor(lgev_fig, cv2.COLOR_RGB2BGR))
            if ok:
                lgev_image = base64.b64encode(buf.tobytes()).decode("utf-8")

        # ---- Create visualization ----
        output_path = os.path.splitext(image_path)[0] + "_segmented.png"
        create_simple_output(
            [img, mask, ov_seg, roi_img, hm, ov_cam],
            ["Original", "U-Net++ mask", "Segmentation overlay",
             "ROI (classifier input)", "Grad-CAM heatmap", "Grad-CAM overlay"],
            output_path
        )

        return {
            "success": True,
            "image_path": image_path,
            "output_path": output_path,
            "pred_class": pred_class,
            "confidence": confidence,
            "lesion_area": lesion_area,
            "lesion_detected": bool(found),
            "all_probs": all_probs,
            "lgev": lgev,
            "lgev_image": lgev_image
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        c_password = request.form['c_password']
        if password != c_password:
            flash("Passwords do not match!", "danger")
            return redirect(url_for('register'))
        existing_user = retrivequery1("SELECT * FROM users WHERE email=%s", (email,))
        if existing_user:
            flash("Email already registered!", "warning")
            return redirect(url_for('register'))
        executionquery("INSERT INTO users (name, email, password) VALUES (%s, %s, %s)", (name, email, password))
        flash("Registration successful! Please login.", "success")
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = retrivequery1("SELECT * FROM users WHERE email=%s AND password=%s", (email, password))
        if user:
            session['user_id'] = user[0][0]
            session['user_name'] = user[0][1]
            flash("Login successful!", "success")
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid credentials!", "danger")
            return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        flash("Please login first!", "warning")
        return redirect(url_for('login'))
    return render_template('dashboard.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user_id' not in session:
        flash("Please login first!", "warning")
        return redirect(url_for('login'))

    if request.method == 'GET':
        return render_template('predict.html')

    # POST - handle image upload and prediction
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400

        # Save uploaded file
        # Short, safe name: random id + original extension only (original names can be very long)
        ext = os.path.splitext(secure_filename(file.filename))[1].lower() or '.png'
        filename = uuid.uuid4().hex + ext
        filepath = os.path.join(WORK_DIR, filename)
        file.save(filepath)

        # Run prediction
        result = run_prediction(filepath)

        if result.get('error'):
            return jsonify({'error': result['error']}), 500

        # Read the result image and convert to base64
        with open(result['output_path'], 'rb') as f:
            img_data = base64.b64encode(f.read()).decode('utf-8')

        # Clean up temporary files
        try:
            os.remove(filepath)
            os.remove(result['output_path'])
        except:
            pass

        # Return JSON response
        return jsonify({
            'success': True,
            'result_image': img_data,
            'pred_class': result['pred_class'],
            'confidence': result['confidence'],
            'lesion_area': result['lesion_area'],
            'lesion_detected': result.get('lesion_detected', True),
            'all_probs': result.get('all_probs', {}),
            'lgev': result.get('lgev'),
            'lgev_image': result.get('lgev_image')
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/logout')
def logout():
    session.clear()
    flash("Logged out.", "info")
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True)