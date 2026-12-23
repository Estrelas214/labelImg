# -*- coding: utf-8 -*-
"""检测器与界面构造测试（对应测试报告 TC-DT、TC-UI 系列）。

无显示环境下需设置 QT_QPA_PLATFORM=offscreen 后执行。
"""
import os
import shutil
import sys
import tempfile
import unittest

from extensions.detector import DetectorUnavailable, YoloDetector, probe

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

_app = None


def ensure_app():
    global _app
    from PyQt5.QtWidgets import QApplication
    _app = QApplication.instance() or QApplication(sys.argv[:1])
    return _app


class TestDetector(unittest.TestCase):
    def test_missing_weights(self):
        with self.assertRaises(DetectorUnavailable) as ctx:
            YoloDetector('no/such/weights.pt')
        self.assertIn('权重', str(ctx.exception))

    def test_probe_without_weights(self):
        self.assertIn('不可用', probe('no/such/weights.pt'))

    def test_detection_as_points(self):
        from extensions.detector import Detection
        d = Detection('person', 0.5, 1, 2, 3, 4)
        self.assertEqual(d.as_points(), [[1, 2], [3, 4]])


class TestDialogs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ensure_app()

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='ui_')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_batch_dialog_build(self):
        from extensions.ui_batch import BatchDialog
        dlg = BatchDialog(classes=['person', 'car'])
        self.assertEqual(dlg.windowTitle(), '批量自动标注')
        self.assertEqual(dlg.conf_spin.value(), 35)
        dlg.close()

    def test_batch_prompt_preview(self):
        from extensions.ui_batch import BatchDialog
        dlg = BatchDialog(classes=['person', 'car', 'dog'])
        dlg.prompt_edit.setText('人和汽车')
        self.assertEqual(dlg.match_table.rowCount(), 2)
        self.assertIn('无', dlg.undefined_label.text())
        dlg.close()

    def test_batch_prompt_undefined(self):
        from extensions.ui_batch import BatchDialog
        dlg = BatchDialog(classes=['person'])
        dlg.prompt_edit.setText('无人机')
        self.assertEqual(dlg.match_table.rowCount(), 0)
        self.assertIn('无人机', dlg.undefined_label.text())
        dlg.close()

    def test_review_dialog_without_image(self):
        from extensions.ui_review import ReviewDialog
        dlg = ReviewDialog(window=None)
        self.assertIn('未打开', dlg.file_label.text())
        dlg.close()

    def test_stats_dialog_invalid_dir(self):
        from extensions.ui_dashboard import StatsDialog
        dlg = StatsDialog(default_dir='/no/such/dir')
        dlg.refresh()
        self.assertEqual(dlg.summary_label.text(), '目录无效')
        dlg.close()

    def test_stats_dialog_empty_dataset(self):
        from extensions.ui_dashboard import StatsDialog
        os.makedirs(os.path.join(self.tmp, 'images'))
        os.makedirs(os.path.join(self.tmp, 'labels'))
        dlg = StatsDialog(default_dir=self.tmp)
        self.assertEqual(dlg.cards['图片总数'].value_label.text(), '0')
        self.assertIn('共扫描', dlg.summary_label.text())
        dlg.close()


if __name__ == '__main__':
    unittest.main()