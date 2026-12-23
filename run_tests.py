#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试入口：统一在无显示环境下运行全部单元测试并输出汇总。

用法：
    python run_tests.py            # 运行 tests/ 下全部用例，只输出汇总
    python run_tests.py -v         # 逐条输出每个用例的执行结果

说明：Qt 在部分无显示环境下退出阶段会因平台插件析构崩溃，本脚本逐条执行用例、
每条结果立即落盘，全部执行完后由父进程汇总，避免退出崩溃影响测试结论。
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, 'tests')


def iter_cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_cases(item)
        else:
            yield item


def worker(verbose: bool) -> int:
    sys.path.insert(0, HERE)
    sys.path.insert(0, TESTS)
    loader = unittest.TestLoader()
    suite = loader.discover(TESTS, top_level_dir=TESTS)
    passed = failed = errored = skipped = 0
    total = 0
    prepared = set()
    for case in iter_cases(suite):
        cls = case.__class__
        if cls not in prepared:
            prepared.add(cls)
            if hasattr(cls, 'setUpClass'):
                cls.setUpClass()
        total += 1
        result = unittest.TestResult()
        case.run(result)
        if result.skipped:
            skipped += 1
            flag = 'SKIP'
        elif result.failures:
            failed += 1
            flag = 'FAIL'
        elif result.errors:
            errored += 1
            flag = 'ERROR'
        else:
            passed += 1
            flag = 'PASS'
        if verbose:
            detail = ''
            for _, tb in result.failures + result.errors:
                detail = ' | ' + tb.strip().splitlines()[-1]
            print('%-5s %s%s' % (flag, case.id().split('tests.')[-1], detail), flush=True)
        for _, tb in result.failures + result.errors:
            sys.stderr.write(tb + '\n')
    sys.stderr.flush()
    print('SUM total=%d pass=%d fail=%d error=%d skip=%d'
          % (total, passed, failed, errored, skipped), flush=True)
    sys.stderr.flush()
    return 0 if failed + errored == 0 else 1


def main() -> int:
    if '--worker' in sys.argv:
        return worker('-v' in sys.argv)
    verbose = '-v' in sys.argv
    cmd = [sys.executable, '-u', os.path.abspath(__file__), '--worker']
    if verbose:
        cmd.append('-v')
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout or ''
    err = proc.stderr or ''
    if verbose:
        print(out)
    line = ''
    for ln in out.splitlines():
        if ln.startswith('SUM '):
            line = ln
    if not line:
        print('测试执行未产出汇总结果，请检查环境。')
        print(err[-2000:])
        return 2
    data = dict(item.split('=') for item in line[4:].split())
    print('共执行 %s 个用例，通过 %s，失败 %s，错误 %s，跳过 %s'
          % (data['total'], data['pass'], data['fail'], data['error'], data['skip']))
    if int(data['fail']) + int(data['error']):
        print('\n失败详情：')
        print(err)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())