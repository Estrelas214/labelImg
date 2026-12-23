# -*- coding: utf-8 -*-
"""提示词解析模块测试用例（对应测试报告 TC-PP 系列）。"""
import unittest

from extensions.prompt_parser import (edit_distance, normalize, parse_prompt,
                                      split_phrases, strip_modifiers)

CLASSES = ['person', 'car', 'dog', 'traffic light', 'bicycle', 'truck']


class TestNormalize(unittest.TestCase):
    def test_fullwidth_and_case(self):
        # 全角字母、全角空格、大写均应收敛为半角小写
        self.assertEqual(normalize('ＣＡＲ　人'), 'car 人')

    def test_punctuation_removed(self):
        # 引号、句号等被清空；顿号保留，交由 split_phrases 切分
        self.assertEqual(normalize('人、车。'), '人、车 ')
        self.assertEqual([p for p in split_phrases(normalize('人、车。')) if p], ['人', '车'])


class TestSplit(unittest.TestCase):
    def test_split_by_conjunction(self):
        parts = split_phrases('人和车以及狗')
        self.assertEqual([p for p in parts if p], ['人', '车', '狗'])

    def test_split_by_comma(self):
        self.assertTrue(len(split_phrases('人，车；狗')) >= 3)


class TestStripModifiers(unittest.TestCase):
    def test_remove_action_words(self):
        self.assertEqual(strip_modifiers('请把图片中的人标注出来'), '人')
        self.assertEqual(strip_modifiers('请把所有车辆都标一下'), '车辆')


class TestEditDistance(unittest.TestCase):
    def test_same(self):
        self.assertEqual(edit_distance('car', 'car'), 0)

    def test_one_substitution(self):
        self.assertEqual(edit_distance('car', 'cat'), 1)

    def test_empty(self):
        self.assertEqual(edit_distance('', 'dog'), 3)


class TestParsePrompt(unittest.TestCase):
    def test_exact_match(self):
        res = parse_prompt('person', CLASSES)
        self.assertEqual(res.names, ['person'])
        self.assertEqual(res.matches[0].method, 'exact')

    def test_alias_match(self):
        res = parse_prompt('给这批图片标注人和汽车', CLASSES)
        self.assertEqual(sorted(res.names), ['car', 'person'])
        self.assertTrue(all(m.method == 'alias' for m in res.matches))

    def test_contain_match(self):
        res = parse_prompt('traffic', CLASSES)
        self.assertEqual(res.names, ['traffic light'])
        self.assertEqual(res.matches[0].method, 'contain')

    def test_fuzzy_match(self):
        res = parse_prompt('persn', CLASSES)
        self.assertEqual(res.names, ['person'])
        self.assertEqual(res.matches[0].method, 'fuzzy')

    def test_undefined_phrase_kept_out(self):
        res = parse_prompt('人和无人机', CLASSES)
        self.assertEqual(res.names, ['person'])
        self.assertIn('无人机', res.undefined)

    def test_deduplicate(self):
        res = parse_prompt('人、行人、人员', CLASSES)
        self.assertEqual(res.names, ['person'])
        self.assertEqual(len(res.matches), 1)

    def test_empty_prompt(self):
        res = parse_prompt('', CLASSES)
        self.assertEqual(res.matches, [])
        self.assertEqual(res.class_ids, [])

    def test_empty_classes(self):
        res = parse_prompt('人和车', [])
        self.assertEqual(res.matches, [])
        self.assertEqual(sorted(res.undefined), ['人', '车'])

    def test_class_id_is_index(self):
        res = parse_prompt('狗', CLASSES)
        self.assertEqual(res.class_ids, [2])


if __name__ == '__main__':
    unittest.main()