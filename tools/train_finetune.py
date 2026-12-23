#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""增量学习辅助脚本：把人工纠错样本组织为训练集、微调模型并安全切换权重。

用法：
    python tools/train_finetune.py build  --root D:/dataset
    python tools/train_finetune.py train  --root D:/dataset -- epochs 20
    python tools/train_finetune.py promote --root D:/dataset --min-gain 0.01
    python tools/train_finetune.py all    --root D:/dataset

build 只依赖标准库，可在未安装 ultralytics 的环境下执行；
train 与 promote 需要安装 ultralytics 并准备基础权重。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys

IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def load_classes(root):
    p = os.path.join(root, 'classes.txt')
    if not os.path.exists(p):
        raise SystemExit('未找到 classes.txt：%s' % p)
    with open(p, encoding='utf-8') as f:
        names = [ln.strip() for ln in f if ln.strip()]
    if not names:
        raise SystemExit('classes.txt 为空')
    return names


def load_records(root):
    p = os.path.join(root, 'feedback', 'corrections.json')
    if not os.path.exists(p):
        raise SystemExit('尚无纠错记录：%s' % p)
    with open(p, encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise SystemExit('corrections.json 结构不是数组')
    # 同一张图多次复核时保留最后一条
    latest = {}
    for rec in data:
        name = rec.get('image')
        if name:
            latest[name] = rec
    return latest


def find_label(root, image_name):
    base = os.path.splitext(image_name)[0]
    for cand in (os.path.join(root, 'labels', base + '.txt'),
                 os.path.join(root, 'labels', base + '.xml'),
                 os.path.join(root, 'images', base + '.xml')):
        if os.path.exists(cand):
            return cand
    return None


def find_image(root, image_name):
    for cand in (os.path.join(root, 'images', image_name),
                 os.path.join(root, image_name)):
        if os.path.exists(cand):
            return cand
    return None


def cmd_build(root, val_ratio=0.15, seed=42):
    names = load_classes(root)
    records = load_records(root)
    out = os.path.join(root, 'feedback')
    img_out = os.path.join(out, 'images')
    lbl_out = os.path.join(out, 'labels')
    for d in (img_out, lbl_out):
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)

    kept, missing = [], []
    for name in sorted(records):
        img = find_image(root, name)
        lbl = find_label(root, name)
        if not img or not lbl:
            missing.append(name)
            continue
        shutil.copy(img, os.path.join(img_out, name))
        shutil.copy(lbl, os.path.join(lbl_out, os.path.basename(lbl)))
        kept.append(name)

    if len(kept) < 2:
        raise SystemExit('可用样本不足 2 张，无法划分训练集与验证集')

    random.Random(seed).shuffle(kept)
    n_val = max(1, int(round(len(kept) * val_ratio)))
    val, train = kept[:n_val], kept[n_val:]

    def write_list(path, items, folder):
        with open(path, 'w', encoding='utf-8') as f:
            for n in items:
                f.write(os.path.join(folder, n) + '\n')

    write_list(os.path.join(out, 'train.txt'), train, 'images')
    write_list(os.path.join(out, 'val.txt'), val, 'images')

    with open(os.path.join(out, 'dataset.yaml'), 'w', encoding='utf-8') as f:
        f.write('path: %s\n' % out.replace('\\', '/'))
        f.write('train: train.txt\nval: val.txt\nnames:\n')
        for i, n in enumerate(names):
            f.write('  %d: %s\n' % (i, n))

    print('样本构建完成：训练 %d 张，验证 %d 张' % (len(train), len(val)))
    if missing:
        print('跳过 %d 张（缺图片或缺标注）：%s' % (len(missing), '、'.join(missing[:5])))
    print('数据配置：%s' % os.path.join(out, 'dataset.yaml'))
    return len(train) + len(val)


def cmd_train(root, base, epochs, imgsz, batch, lr0):
    try:
        from ultralytics import YOLO
    except Exception:
        raise SystemExit('未安装 ultralytics，请先执行 pip install ultralytics')
    cfg = os.path.join(root, 'feedback', 'dataset.yaml')
    if not os.path.exists(cfg):
        raise SystemExit('缺少数据配置，请先执行 build')
    model = YOLO(base)
    result = model.train(data=cfg, epochs=epochs, imgsz=imgsz, batch=batch,
                         lr0=lr0, patience=5, project=os.path.join(root, 'feedback', 'runs'),
                         name='finetune', exist_ok=True)
    best = os.path.join(str(result.save_dir), 'weights', 'best.pt')
    print('训练完成，最佳权重：%s' % best)
    return best


def cmd_promote(root, min_gain, new_weights=None):
    try:
        from ultralytics import YOLO
    except Exception:
        raise SystemExit('未安装 ultralytics，请先执行 pip install ultralytics')
    cfg = os.path.join(root, 'feedback', 'dataset.yaml')
    new_weights = new_weights or os.path.join(root, 'feedback', 'runs', 'finetune',
                                              'weights', 'best.pt')
    current = os.path.join(root, 'weights', 'current.pt')
    backup = os.path.join(root, 'weights', 'backup.pt')
    if not os.path.exists(new_weights):
        raise SystemExit('未找到新权重：%s' % new_weights)

    def map50(w):
        m = YOLO(w).val(data=cfg, split='val', verbose=False)
        return float(m.box.map50)

    new_score = map50(new_weights)
    old_score = map50(current) if os.path.exists(current) else 0.0
    print('验证集 mAP50：新权重 %.4f，当前权重 %.4f' % (new_score, old_score))
    if new_score - old_score < min_gain:
        print('提升未达 %.2f，保留当前权重' % min_gain)
        return False
    os.makedirs(os.path.dirname(current), exist_ok=True)
    if os.path.exists(current):
        shutil.copy(current, backup)
    shutil.copy(new_weights, current)
    print('权重已切换，旧权重备份为 %s' % backup)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description='纠错样本构建与增量学习')
    ap.add_argument('command', choices=['build', 'train', 'promote', 'all'])
    ap.add_argument('--root', required=True, help='数据集根目录（含 images、labels、classes.txt）')
    ap.add_argument('--base', default='yolov8n.pt', help='基础权重')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr0', type=float, default=0.001)
    ap.add_argument('--min-gain', type=float, default=0.01)
    ap.add_argument('--new-weights', default=None)
    args = ap.parse_args(argv)

    if args.command == 'build':
        cmd_build(args.root)
    elif args.command == 'train':
        cmd_train(args.root, args.base, args.epochs, args.imgsz, args.batch, args.lr0)
    elif args.command == 'promote':
        cmd_promote(args.root, args.min_gain, args.new_weights)
    else:
        cmd_build(args.root)
        best = cmd_train(args.root, args.base, args.epochs, args.imgsz,
                         args.batch, args.lr0)
        cmd_promote(args.root, args.min_gain, best)
    return 0


if __name__ == '__main__':
    sys.exit(main())