#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""集成验收脚本：把标注、写盘、复核、统计串成一条真实链路。

用法：
    python tools/acceptance_check.py [-v]

覆盖四组场景：人工标注的保存与回读、YOLO 格式的保存与回读、
AI 结果与人工结果的差异识别、统计口径与手算结果的一致性。
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from PyQt5.QtWidgets import QApplication  # noqa: E402

from extensions.batch_worker import write_yolo  # noqa: E402
from extensions.dataset_stats import scan  # noqa: E402
from extensions.detector import Detection  # noqa: E402
from extensions.diff import Shape, compare, summarize  # noqa: E402
from libs.labelFile import LabelFile  # noqa: E402

DEMO = os.path.join(HERE, 'demo', 'demo.jpg')
RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond), detail))


def shapes_dict():
    def s(label, x1, y1, x2, y2):
        return {'label': label, 'points': [[x1, y1], [x2, y2]], 'difficult': 0,
                'line_color': None, 'fill_color': None}
    return [s('person', 60, 80, 220, 400), s('dog', 300, 260, 470, 390)]


def main():
    if not os.path.exists(DEMO):
        print('缺少演示图片 demo/demo.jpg')
        return 2
    app = QApplication(sys.argv[:1])  # noqa: F841  QImage 需要应用实例
    root = tempfile.mkdtemp(prefix='accept_')
    try:
        img_dir = os.path.join(root, 'images')
        lbl_dir = os.path.join(root, 'labels')
        os.makedirs(img_dir)
        os.makedirs(lbl_dir)
        img = os.path.join(img_dir, 'demo.jpg')
        shutil.copy(DEMO, img)
        with open(os.path.join(root, 'classes.txt'), 'w', encoding='utf-8') as f:
            f.write('person\ndog\ncar\n')

        # IT-01 人工标注保存为 VOC 并回读
        lf = LabelFile()
        lf.save_pascal_voc_format(os.path.join(lbl_dir, 'demo.xml'),
                                  shapes_dict(), img, None)
        res = scan(root)
        check('IT-01 VOC 保存后回读 2 个框',
              res.labeled_total == 1 and res.box_total == 2,
              'labeled=%d boxes=%d' % (res.labeled_total, res.box_total))

        # IT-02 同一图片写为 YOLO 并回读
        os.remove(os.path.join(lbl_dir, 'demo.xml'))
        dets = [Detection('person', 0.9, 60, 80, 220, 400),
                Detection('dog', 0.8, 300, 260, 470, 390)]
        write_yolo(os.path.join(lbl_dir, 'demo.txt'), dets, ['person', 'dog', 'car'],
                   640, 480)
        res = scan(root)
        check('IT-02 YOLO 保存后回读 2 个框',
              res.box_total == 2 and res.class_counter['dog'] == 1,
              'boxes=%d dog=%d' % (res.box_total, res.class_counter['dog']))

        # IT-03 统计口径与手算一致
        open(os.path.join(img_dir, 'blank.jpg'), 'wb').write(open(DEMO, 'rb').read())
        res = scan(root)
        check('IT-03 完成率 50%、平均每图 2.0 框',
              res.image_total == 2 and abs(res.coverage - 0.5) < 1e-9
              and abs(res.avg_boxes - 2.0) < 1e-9,
              'images=%d coverage=%.2f avg=%.1f'
              % (res.image_total, res.coverage, res.avg_boxes))

        # IT-04 差异识别：AI 漏标一个、多标一个、类别判错一个
        ai = [Shape('person', [[60, 80], [220, 400]]),
              Shape('dog', [[300, 260], [470, 390]]),
              Shape('car', [[10, 10], [50, 50]])]
        final = [Shape('person', [[60, 80], [220, 400]]),
                 Shape('cat', [[300, 260], [470, 390]]),
                 Shape('bicycle', [[500, 100], [600, 200]])]
        ops = compare(ai, final)
        stat = summarize(ops)
        check('IT-04 误检 1、漏检 1、改类 1',
              stat['delete'] == 1 and stat['add'] == 1 and stat['relabel'] == 1,
              str(stat))

        # IT-05 位置微调在容差内不产生记录
        ops = compare([Shape('person', [[60, 80], [220, 400]])],
                      [Shape('person', [[61, 81], [221, 401]])])
        check('IT-05 容差内微调不记差异', ops == [], str(ops))
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print('%-44s %s' % ('检查项', '结果'))
    for name, ok, detail in RESULTS:
        print('%-44s %s  %s' % (name, 'PASS' if ok else 'FAIL', detail))
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print('\n集成验收：%d/%d 通过' % (passed, len(RESULTS)))
    sys.stdout.flush()
    os._exit(0 if passed == len(RESULTS) else 1)


if __name__ == '__main__':
    sys.exit(main())