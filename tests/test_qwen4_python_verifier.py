import unittest

from strata_kernels.python_verifier import run_cases


class PythonJudge(unittest.TestCase):
    def test_cases_and_isolation(self):
        cases = [{"stdin": "3 1 2\n", "stdout": "1 2 3\n"}, {"stdin": "-4 9\n", "stdout": "-4 9\n"}]
        self.assertTrue(run_cases("print(*sorted(map(int,input().split())))", cases))
        self.assertFalse(run_cases("print(input())", cases))
        self.assertFalse(run_cases("print(open('/etc/hostname').read())", [{"stdin": "", "stdout": ""}]))
        self.assertFalse(run_cases("print('x'*200000)", [{"stdin": "", "stdout": ""}]))
