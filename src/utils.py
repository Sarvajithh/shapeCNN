import random
from collections import Counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

import classifier.configs.config as C


def _hsv_mask_crops(img_bgr, min_area, max_bbox):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (C.BLUR_KSIZE, C.BLUR_KSIZE), 0)
    diff = cv2.absdiff(gray, blur)

    mask = ((S > C.SAT_THRESH) | (diff > C.DIFF_THRESH)).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w > max_bbox or h > max_bbox:
            continue
        boxes.append((x, y, w, h))
    return boxes


def _mser_crops(img_bgr, min_area, max_bbox):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mser = cv2.MSER_create(_min_area=int(min_area * 0.7),
                            _max_area=int(max_bbox * max_bbox))
    regions, _ = mser.detectRegions(gray)
    boxes = []
    for pts in regions:
        x, y, w, h = cv2.boundingRect(pts.reshape(-1, 1, 2))
        if w > max_bbox or h > max_bbox:
            continue
        if w * h < min_area:
            continue
        boxes.append((x, y, w, h))
    return boxes


def _iou(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    iy = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    inter = ix * iy
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def _nms(boxes, iou_thr=C.NMS_IOU_THR):
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for b in boxes:
        if all(_iou(b, k) < iou_thr for k in kept):
            kept.append(b)
    return kept


def get_object_crops(img_bgr, target_n=4, min_area=None, max_bbox=None):
    min_area = C.MIN_AREA if min_area is None else min_area
    max_bbox = C.MAX_BBOX if max_bbox is None else max_bbox
    H, W = img_bgr.shape[:2]
    pad = 4

    def _extract(boxes):
        crops = []
        for (x, y, w, h) in boxes:
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(W, x + w + pad)
            y2 = min(H, y + h + pad)
            crop = img_bgr[y1:y2, x1:x2]
            if crop.size > 0:
                crops.append((crop, x, y, w, h))
        return crops

    b1 = _hsv_mask_crops(img_bgr, min_area, max_bbox)
    b2 = _hsv_mask_crops(img_bgr, int(min_area * 0.4), max_bbox)
    b3 = _mser_crops(img_bgr, min_area, max_bbox)
    all_boxes = _nms(b1 + b2 + b3)

    if len(all_boxes) >= target_n:
        all_boxes = sorted(all_boxes, key=lambda b: b[2] * b[3], reverse=True)[:target_n]
        return _extract(all_boxes)

    for min_a in [40, 20, 10]:
        for max_b in [300, 400]:
            b_extra = _hsv_mask_crops(img_bgr, min_a, max_b)
            combined = _nms(all_boxes + b_extra)
            if len(combined) >= target_n:
                combined = sorted(combined, key=lambda b: b[2] * b[3], reverse=True)[:target_n]
                return _extract(combined)
        all_boxes = _nms(all_boxes + _hsv_mask_crops(img_bgr, min_a, max_bbox))

    all_boxes = sorted(all_boxes, key=lambda b: b[2] * b[3], reverse=True)[:target_n]
    return _extract(all_boxes)


def cv_shape_label(crop_bgr, return_conf=False):
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return ('cube', 0.3) if return_conf else 'cube'

    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    if peri == 0 or area == 0:
        return ('cube', 0.3) if return_conf else 'cube'

    circ = 4 * np.pi * area / (peri * peri)

    _, _, w, h = cv2.boundingRect(cnt)
    asp = w / h if h > 0 else 1.0

    approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
    n_verts = len(approx)

    ellipse_ratio = 1.0
    if len(cnt) >= 5:
        try:
            (ex, ey), (ma, mi), angle = cv2.fitEllipse(cnt)
            ellipse_ratio = mi / ma if ma > 0 else 1.0
        except Exception:
            ellipse_ratio = 1.0

    moments = cv2.moments(cnt)
    hu = cv2.HuMoments(moments).flatten()
    m1 = -np.sign(hu[0]) * np.log10(abs(hu[0]) + 1e-10)

    sphere_score = (
        0.40 * circ +
        0.35 * ellipse_ratio +
        0.25 * (1.0 - abs(asp - 1.0))
    )

    is_square_asp = 0.75 < asp < 1.30

    if circ > C.CV_CONF_HIGH and ellipse_ratio > 0.78 and is_square_asp:
        label, conf = 'sphere', min(1.0, sphere_score * 1.4)
    elif circ < C.CV_CONF_LOW or n_verts <= 6:
        if n_verts <= 5 and asp > 0.60:
            label, conf = 'cube', 0.75
        elif n_verts <= 6:
            label, conf = 'cube', 0.65
        else:
            label, conf = 'cylinder', 0.70
    elif C.CV_CONF_LOW <= circ <= C.CV_CONF_HIGH:
        label = 'sphere' if sphere_score > 0.65 else 'cylinder'
        conf = 0.40
    else:
        label, conf = 'cylinder', 0.70

    return (label, conf) if return_conf else label


train_tf = transforms.Compose([
    transforms.Resize((C.CROP_SIZE + 10, C.CROP_SIZE + 10)),
    transforms.RandomCrop(C.CROP_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.RandomPerspective(distortion_scale=0.25, p=0.5),
    transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.4, hue=0.08),
    transforms.RandomGrayscale(p=0.15),
    transforms.RandomResizedCrop(C.CROP_SIZE, scale=(0.75, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

val_tf = transforms.Compose([
    transforms.Resize((C.CROP_SIZE, C.CROP_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

_tta_tfs = [
    val_tf,
    transforms.Compose([transforms.RandomHorizontalFlip(p=1.0), val_tf]),
    transforms.Compose([transforms.RandomVerticalFlip(p=1.0), val_tf]),
    transforms.Compose([transforms.RandomRotation((90, 90)), val_tf]),
    transforms.Compose([transforms.RandomRotation((180, 180)), val_tf]),
    transforms.Compose([transforms.RandomRotation((270, 270)), val_tf]),
]


class CropDataset(Dataset):
    def __init__(self, crop_store, transform):
        self.samples = []
        self.transform = transform
        for idx, cls in enumerate(C.SHAPE_CLASSES):
            for crop_bgr in crop_store[cls]:
                self.samples.append((crop_bgr, idx))
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        crop_bgr, label = self.samples[i]
        img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        return self.transform(img), label

    def class_weights(self):
        counts = Counter(lbl for _, lbl in self.samples)
        total = len(self.samples)
        w_cls = {cls: total / (len(C.SHAPE_CLASSES) * cnt) for cls, cnt in counts.items()}
        return [w_cls[lbl] for _, lbl in self.samples]


class ValWrapper(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.tf = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, i):
        crop_bgr, label = self.subset.dataset.samples[self.subset.indices[i]]
        img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        return self.tf(img), label


def mixup_batch(imgs, labels, alpha=C.MIXUP_ALPHA):
    if alpha <= 0:
        return imgs, F.one_hot(labels, 3).float()
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    mixed = lam * imgs + (1 - lam) * imgs[idx]
    y_a = F.one_hot(labels, 3).float()
    y_b = F.one_hot(labels[idx], 3).float()
    labels_mixed = lam * y_a + (1 - lam) * y_b
    return mixed, labels_mixed


@torch.no_grad()
def predict_crop_probs(model, crop_bgr, n_tta=C.TTA_N):
    pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    tfs = _tta_tfs[:n_tta]
    batch = torch.stack([tf(pil) for tf in tfs]).to(C.DEVICE)
    logits = model(batch)
    probs = F.softmax(logits, dim=1).mean(0)
    return probs.cpu().numpy()


def apply_rule(shapes):
    c = Counter(shapes)
    sq = c.get('cube', 0)
    cy = c.get('cylinder', 0)
    sp = c.get('sphere', 0)
    if sq == 1 and cy == 2 and sp == 1:
        return 1
    if sq == 3 and sp == 1:
        return 1
    if sp == 3 and sq == 1:
        return 1
    return 0


def apply_rule_soft(probs_list):
    if not probs_list:
        return 0
    hard_shapes = [C.SHAPE_CLASSES[np.argmax(p)] for p in probs_list]
    hard_pred = apply_rule(hard_shapes)

    summed = np.sum(probs_list, axis=0)
    rules_pos = [
        np.array([1, 2, 1]),
        np.array([3, 0, 1]),
        np.array([1, 0, 3]),
    ]
    scores_pos = [np.dot(summed, r) / (np.linalg.norm(summed) * np.linalg.norm(r) + 1e-8)
                  for r in rules_pos]
    soft_pred = 1 if max(scores_pos) > 0.85 else 0

    return hard_pred if hard_pred == soft_pred else hard_pred


@torch.no_grad()
def predict_full_image(model, img_path, use_tta=True):
    img = cv2.imread(str(img_path))
    if img is None:
        return 0, []
    crops = get_object_crops(img, target_n=4)
    if not crops:
        return 0, []

    probs_list = []
    shapes = []
    for (crop, *_) in crops:
        p = predict_crop_probs(model, crop, n_tta=C.TTA_N if use_tta else 1)
        probs_list.append(p)
        shapes.append(C.SHAPE_CLASSES[int(np.argmax(p))])

    return apply_rule_soft(probs_list), shapes


def predict_robust(model, img_path):
    best_crops = None
    for min_a in [60, 30, 15]:
        for max_b in [250, 350, 450]:
            img = cv2.imread(str(img_path))
            crops = get_object_crops(img, target_n=4, min_area=min_a, max_bbox=max_b)
            if len(crops) == 4:
                probs_list = [predict_crop_probs(model, c) for (c, *_) in crops]
                shapes = [C.SHAPE_CLASSES[int(np.argmax(p))] for p in probs_list]
                return apply_rule_soft(probs_list), shapes
            if best_crops is None or abs(len(crops) - 4) < abs(len(best_crops) - 4):
                best_crops = crops
    if not best_crops:
        return 0, []
    probs_list = [predict_crop_probs(model, c) for (c, *_) in best_crops]
    shapes = [C.SHAPE_CLASSES[int(np.argmax(p))] for p in probs_list]
    return apply_rule_soft(probs_list), shapes
