# test_math_utils.py -- simple checks for math_utils.py.

from math_utils import add, is_even, multiply


def check(name, condition):
    if condition:
        print(f"PASS: {name}")
    else:
        print(f"FAIL: {name}")
        raise AssertionError(name)


if __name__ == "__main__":
    check("add 2 and 3", add(2, 3) == 5)
    check("add 10 and 4", add(10, 4) == 14)
    check("add negative numbers", add(-2, -3) == -5)
    check("multiply 3 and 4", multiply(3, 4) == 12)
    check("is_even 4", is_even(4) is True)
    check("is_even 7", is_even(7) is False)
    print("All tests passed!")
