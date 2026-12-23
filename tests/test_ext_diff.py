# -*- coding: utf-8 -*-
"""差异比较模块测试用例（对应测试报告 TC-DI 系列）。"""
import unittest

from extensions.diff import Op, Shape, compare, iou, summarize


def box(x1, y1, x2, y2, label='person'):
    return Shape(label, [[x1, y1], [x2, y2]])


class TestIoU(unittest.TestCase):
    def test_same_box(self):
        self.assertAlmostEqual(iou(box(0, 0, 10, 10), box(0, 0, 10, 10)), 1.0)

    def test_disjoint(self):
        self.assertEqual(iou(box(0, 0, 10, 10), box(20, 20, 30, 30)), 0.0)

    def test_half_overlap(self):
        # 两个 10x10 的框横向重叠 5，交并比为 50/150
        self.assertAlmostEqual(iou(box(0, 0, 10, 10), box(5, 0, 15, 10)), 1 / 3)


class TestCompare(unittest.TestCase):
    def test_identical_no_op(self):
        ops = compare([box(10, 10, 100, 100)], [box(10, 10, 100, 100)])
        self.assertEqual(ops, [])

    def test_modify_within_tolerance_ignored(self):
        ops = compare([box(10, 10, 100, 100)], [box(11, 11, 101, 101)], tol=2.0)
        self.assertEqual(ops, [])

    def test_modify_beyond_tolerance(self):
        # 位移 5 像素，交并比仍高于 0.5，应记为位置调整
        ops = compare([box(10, 10, 100, 100)], [box(15, 15, 105, 105)])
        self.assertEqual(len(ops), 1)
        self.assertEqual(ops[0].kind, 'modify')

    def test_large_shift_becomes_delete_add(self):
        # 位移过大导致交并比低于阈值，视为两个不同目标
        ops = compare([box(10, 10, 100, 100)], [box(30, 30, 120, 120)])
        self.assertEqual(sorted(o.kind for o in ops), ['add', 'delete'])

    def test_relabel(self):
        ops = compare([box(10, 10, 100, 100, 'dog')], [box(10, 10, 100, 100, 'person')])
        self.assertEqual([o.kind for o in ops], ['relabel'])
        self.assertEqual(ops[0].before, 'dog')
        self.assertEqual(ops[0].after, 'person')

    def test_delete_false_positive(self):
        ops = compare([box(10, 10, 100, 100), box(300, 300, 400, 400)],
                      [box(10, 10, 100, 100)])
        self.assertEqual([o.kind for o in ops], ['delete'])
        self.assertEqual(ops[0].index, 1)

    def test_add_missed(self):
        ops = compare([box(10, 10, 100, 100)], [box(10, 10, 100, 100),
                                                box(300, 300, 400, 400)])
        self.assertEqual([o.kind for o in ops], ['add'])

    def test_mixed_case(self):
        ai = [box(10, 10, 100, 100), box(300, 300, 400, 400, 'dog')]
        final = [box(15, 15, 105, 105), box(600, 600, 700, 700, 'bicycle')]
        ops = compare(ai, final)
        kinds = sorted(o.kind for o in ops)
        self.assertEqual(kinds, ['add', 'delete', 'modify'])

    def test_no_cross_match(self):
        # 两个 AI 框不应匹配到同一个最终框
        ai = [box(0, 0, 50, 50), box(1, 1, 50, 50)]
        final = [box(0, 0, 50, 50)]
        ops = compare(ai, final)
        self.assertEqual([o.kind for o in ops], ['delete'])

    def test_summarize(self):
        ops = [Op('add', 0), Op('add', 1), Op('delete', 2), Op('relabel', 3)]
        self.assertEqual(summarize(ops),
                         {'add': 2, 'delete': 1, 'modify': 0, 'relabel': 1})

    def test_both_empty(self):
        self.assertEqual(compare([], []), [])


if __name__ == '__main__':
    unittest.main()