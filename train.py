import random
from pathlib import Path
from collections import Counter

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from PIL import Image
from tqdm import tqdm

import configs.config as C
from src.model import ShapeCNN
from src.utils import (
    get_object_crops, cv_shape_label, train_tf, val_tf,
    CropDataset, ValWrapper, mixup_batch,
)


def build_crop_store(images):
    store = {cls: [] for cls in C.SHAPE_CLASSES}
    for img_path in tqdm(images, desc='Extracting crops'):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        crops = get_object_crops(img, target_n=4)
        for (crop, x, y, w, h) in crops:
            lbl, conf = cv_shape_label(crop, return_conf=True)
            if conf < C.MIN_LABEL_CONF:
                continue
            store[lbl].append(crop)
    return store


def run_epoch(model, loader, criterion, optimizer=None, scheduler=None, mixup_alpha=C.MIXUP_ALPHA):
    train = optimizer is not None
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs, labels = imgs.to(C.DEVICE), labels.to(C.DEVICE)
            if train:
                imgs_m, labels_m = mixup_batch(imgs, labels, alpha=mixup_alpha)
                optimizer.zero_grad()
                logits = model(imgs_m)
                loss = -(labels_m * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                with torch.no_grad():
                    pred = model(imgs).argmax(1)
            else:
                logits = model(imgs)
                loss = criterion(logits, labels)
                pred = logits.argmax(1)
            total_loss += loss.item() * imgs.size(0)
            correct += (pred == labels).sum().item()
            total += imgs.size(0)
    return total_loss / total, correct / total


def make_loaders(crop_store):
    full_ds = CropDataset(crop_store, train_tf)
    n_val = int(0.10 * len(full_ds))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(C.SEED)
    )
    val_ds_proper = ValWrapper(val_ds, val_tf)

    all_weights = full_ds.class_weights()
    train_weights = [all_weights[i] for i in train_ds.indices]
    sampler = WeightedRandomSampler(train_weights, num_samples=len(train_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=C.BATCH_SIZE, sampler=sampler,
                               num_workers=C.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds_proper, batch_size=C.BATCH_SIZE, shuffle=False,
                             num_workers=C.NUM_WORKERS, pin_memory=True)
    return train_loader, val_loader


def main():
    train_path = Path(C.TRAIN_DIR)
    all_train = (list(train_path.glob('**/*.jpg')) +
                 list(train_path.glob('**/*.png')) +
                 list(train_path.glob('**/*.jpeg')))
    random.shuffle(all_train)

    n_ft = max(1, int(len(all_train) * C.FINETUNE_SPLIT))
    finetune_images = all_train[:n_ft]
    crop_images = all_train[n_ft:]
    print(f'Crop-pool images: {len(crop_images)} | Fine-tune pool: {len(finetune_images)}')

    crop_store = build_crop_store(crop_images)
    print(f'Crops stored: {Counter({k: len(v) for k, v in crop_store.items()})}')

    train_loader, val_loader = make_loaders(crop_store)

    model = ShapeCNN(num_classes=3).to(C.DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=C.LR, weight_decay=2e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=C.LR, steps_per_epoch=len(train_loader),
        epochs=C.NUM_EPOCHS, pct_start=0.1,
    )

    best_acc, patience_c = 0.0, 0
    for epoch in range(1, C.NUM_EPOCHS + 1):
        tl, ta = run_epoch(model, train_loader, criterion, optimizer, scheduler)
        vl, va = run_epoch(model, val_loader, criterion)
        flag = ''
        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), C.CKPT)
            patience_c = 0
            flag = ' *'
        else:
            patience_c += 1
        print(f'Ep {epoch:02d}/{C.NUM_EPOCHS} | Train {ta*100:.2f}% loss={tl:.4f} | '
              f'Val {va*100:.2f}% loss={vl:.4f}{flag}')
        if patience_c >= C.PATIENCE:
            print(f'Early stop at epoch {epoch}')
            break
    print(f'Best val acc: {best_acc*100:.2f}%')

    model.load_state_dict(torch.load(C.CKPT, map_location=C.DEVICE))
    model.eval()

    @torch.no_grad()
    def cnn_shape_label(crop_bgr):
        pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        t = val_tf(pil).unsqueeze(0).to(C.DEVICE)
        idx = model(t).argmax(1).item()
        return C.IDX2SHAPE[idx]

    ft_store = {cls: [] for cls in C.SHAPE_CLASSES}
    for img_path in tqdm(finetune_images, desc='CNN re-labelling held-out crops'):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        crops = get_object_crops(img, target_n=4)
        for (crop, *_) in crops:
            ft_store[cnn_shape_label(crop)].append(crop)

    ft_full = CropDataset(ft_store, train_tf)
    ft_weights = ft_full.class_weights()
    ft_sampler = WeightedRandomSampler(ft_weights, num_samples=len(ft_weights), replacement=True)
    ft_loader = DataLoader(ft_full, batch_size=C.BATCH_SIZE, sampler=ft_sampler,
                            num_workers=C.NUM_WORKERS, pin_memory=True)

    ft_optimizer = optim.AdamW(model.parameters(), lr=C.FT_LR, weight_decay=2e-4)
    ft_scheduler = optim.lr_scheduler.CosineAnnealingLR(ft_optimizer, T_max=C.FT_EPOCHS, eta_min=1e-6)

    best_ft_acc = 0.0
    for epoch in range(1, C.FT_EPOCHS + 1):
        tl, ta = run_epoch(model, ft_loader, criterion, ft_optimizer, mixup_alpha=0.1)
        vl, va = run_epoch(model, val_loader, criterion)
        ft_scheduler.step()
        flag = ''
        if va > best_ft_acc:
            best_ft_acc = va
            torch.save(model.state_dict(), C.CKPT_FT)
            flag = ' *'
        print(f'FT {epoch:02d}/{C.FT_EPOCHS} | Train {ta*100:.2f}% | Val {va*100:.2f}%{flag}')
    print(f'Best fine-tuned val acc: {best_ft_acc*100:.2f}%')

    best_ckpt = C.CKPT_FT if best_ft_acc >= best_acc else C.CKPT
    print(f'Final model checkpoint: {best_ckpt}')


if __name__ == '__main__':
    main()
