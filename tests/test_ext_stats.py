# -*- coding: utf-8 -*-
"""统计模块与批量写盘测试用例（对应测试报告 TC-ST、TC-BW 系列）。"""
import os
import shutil
import tempfile
import unittest

from extensions.batch_worker import (label_path_for, list_images, write_voc,
                                     write_yolo)
from extensions.dataset_stats import load_classes, scan, to_rows
from extensions.detector import Detection

VOC = """<annotation>
  <filename>{name}</filename>
  <size><width>640</width><height>480</height><depth>3</depth></size>
  <object><name>person</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>100</xmax><ymax>200</ymax></bndbox></object>
  <object><name>car</name><bndbox><xmin>200</xmin><ymin>50</ymin><xmax>300</xmax><ymax>150</ymax></bndbox></object>
</annotation>
"""


class TempDataset(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='ds_')
        self.images = os.path.join(self.root, 'images')
        self.labels = os.path.join(self.root, 'labels')
        os.makedirs(self.images)
        os.makedirs(self.labels)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def touch(self, *parts):
        p = os.path.join(*parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'wb') as f:
            f.write(b'\x00')
        return p


class TestScan(TempDataset):
    def test_empty_dir(self):
        res = scan(self.root)
        self.assertEqual(res.image_total, 0)
        self.assertEqual(res.box_total, 0)
        self.assertEqual(res.coverage, 0.0)

    def test_voc_count(self):
        self.touch(self.images, 'a.jpg')
        with open(os.path.join(self.labels, 'a.xml'), 'w', encoding='utf-8') as f:
            f.write(VOC.format(name='a.jpg'))
        res = scan(self.root)
        self.assertEqual(res.image_total, 1)
        self.assertEqual(res.labeled_total, 1)
        self.assertEqual(res.box_total, 2)
        self.assertEqual(res.class_counter['person'], 1)
        self.assertAlmostEqual(res.coverage, 1.0)
        self.assertAlmostEqual(res.avg_boxes, 2.0)

    def test_yolo_count(self):
        self.touch(self.images, 'b.jpg')
        with open(os.path.join(self.root, 'classes.txt'), 'w', encoding='utf-8') as f:
            f.write('person\ncar\n')
        with open(os.path.join(self.labels, 'b.txt'), 'w', encoding='utf-8') as f:
            f.write('0 0.5 0.5 0.2 0.2\n1 0.4 0.4 0.1 0.1\n1 0.6 0.6 0.1 0.1\n')
        res = scan(self.root)
        self.assertEqual(res.box_total, 3)
        self.assertEqual(res.class_counter['car'], 2)

    def test_broken_file_skipped(self):
        self.touch(self.images, 'c.jpg')
        with open(os.path.join(self.labels, 'c.xml'), 'w', encoding='utf-8') as f:
            f.write('<annotation><object>')
        res = scan(self.root)
        self.assertEqual(res.unparsable, 1)
        self.assertEqual(res.box_total, 0)

    def test_unlabeled_image_not_counted(self):
        self.touch(self.images, 'd.jpg')
        res = scan(self.root)
        self.assertEqual(res.image_total, 1)
        self.assertEqual(res.labeled_total, 0)

    def test_bins(self):
        self.touch(self.images, 'e.jpg')
        with open(os.path.join(self.labels, 'e.xml'), 'w', encoding='utf-8') as f:
            f.write(VOC.format(name='e.jpg'))
        res = scan(self.root)
        bins = dict(res.bins())
        self.assertEqual(bins['0-4'], 1)
        self.assertEqual(bins['5-9'], 0)

    def test_max_class_ratio(self):
        self.touch(self.images, 'f.jpg')
        with open(os.path.join(self.labels, 'f.xml'), 'w', encoding='utf-8') as f:
            f.write(VOC.format(name='f.jpg'))
        res = scan(self.root)
        self.assertAlmostEqual(res.max_class_ratio, 0.5)

    def test_to_rows_keys(self):
        rows = dict(to_rows(scan(self.root)))
        for k in ('图片总数', '已标注图片', '标注完成率', '标注框总数',
                  '平均每图框数', '类别数', '最大类别占比'):
            self.assertIn(k, rows)

    def test_load_classes_from_root(self):
        with open(os.path.join(self.root, 'classes.txt'), 'w', encoding='utf-8') as f:
            f.write('person\n\ncar\n')
        self.assertEqual(load_classes(self.root), ['person', 'car'])


class TestBatchWrite(TempDataset):
    def test_label_path_voc(self):
        p = label_path_for('/tmp/x/a.jpg', 'xml')
        self.assertTrue(p.endswith('a.xml'))

    def test_label_path_yolo(self):
        p = label_path_for('/tmp/x/a.jpg', 'txt')
        self.assertTrue(p.endswith(os.path.join('labels', 'a.txt')))

    def test_list_images_filter(self):
        self.touch(self.root, 'a.jpg')
        self.touch(self.root, 'b.txt')
        self.assertEqual(len(list_images(self.root)), 1)

    def test_list_images_missing_dir(self):
        self.assertEqual(list_images('/no/such/dir'), [])

    def test_write_voc_fields(self):
        dets = [Detection('person', 0.9, 10.4, 20.6, 100.2, 200.9)]
        p = os.path.join(self.root, 'o.xml')
        write_voc(p, dets, 'o.jpg', 640, 480)
        text = open(p, encoding='utf-8').read()
        self.assertIn('<name>person</name>', text)
        self.assertIn('<xmin>10</xmin>', text)
        self.assertIn('<xmax>100</xmax>', text)
        self.assertIn('<width>640</width>', text)
        self.assertIn('<filename>o.jpg</filename>', text)

    def test_write_yolo_normalized(self):
        dets = [Detection('car', 0.8, 160, 120, 320, 240)]
        p = os.path.join(self.root, 'labels', 'y.txt')
        write_yolo(p, dets, ['person', 'car'], 640, 480)
        line = open(p, encoding='utf-8').read().strip()
        parts = line.split()
        self.assertEqual(parts[0], '1')
        self.assertAlmostEqual(float(parts[1]), 0.375, places=6)
        self.assertAlmostEqual(float(parts[2]), 0.375, places=6)
        self.assertAlmostEqual(float(parts[3]), 0.25, places=6)
        self.assertAlmostEqual(float(parts[4]), 0.25, places=6)

    def test_write_yolo_unknown_label_dropped(self):
        dets = [Detection('unknown', 0.8, 10, 10, 50, 50)]
        p = os.path.join(self.root, 'labels', 'z.txt')
        write_yolo(p, dets, ['person'], 640, 480)
        self.assertEqual(open(p, encoding='utf-8').read().strip(), '')

    def test_write_yolo_zero_area_dropped(self):
        dets = [Detection('person', 0.8, 10, 10, 10, 10)]
        p = os.path.join(self.root, 'labels', 'w.txt')
        write_yolo(p, dets, ['person'], 640, 480)
        self.assertEqual(open(p, encoding='utf-8').read().strip(), '')


if __name__ == '__main__':
    unittest.main()