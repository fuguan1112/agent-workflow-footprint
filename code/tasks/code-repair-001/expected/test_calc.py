from calc import add


def test_positive():
    assert add(2, 3) == 5


def test_negative():
    assert add(-2, -3) == -5


def test_mixed():
    assert add(-2, 3) == 1
    assert add(2, -3) == -1
