from parser import parse_line


def test_basic():
    assert parse_line("a=1") == {"key": "a", "value": 1}


def test_spaces_around_key():
    assert parse_line("b = 2") == {"key": "b", "value": 2}


def test_legacy_format():
    assert parse_line("c=3") == {"key": "c", "value": 3}
