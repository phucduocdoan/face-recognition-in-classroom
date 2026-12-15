import numpy as np

from scripts.xsession_sheet import best_match, pick_even, sheet, top_per_id


def test_match_and_top():
    gal = np.eye(4, dtype=np.float32)
    labels = ['a', 'a', 'b', 'b']
    q = np.array([[1, 0, 0, 0], [.8, .6, 0, 0], [0, 0, 1, 0], [0, .1, .9, 0], [0, 0, 0, 1]], np.float32)
    ids, cos = best_match(q, gal, labels)
    assert list(ids) == ['a', 'a', 'b', 'b', 'b']
    top = top_per_id(ids, cos, 2)
    assert list(top['a']) == [0, 1] and list(top['b']) == [2, 4]


def test_sheet_shape():
    img = np.zeros((50, 60, 3), np.uint8)
    s = sheet([img] * 3, [('c', [img, None])], size=32)
    assert s.shape == (64, 96, 3)
    assert pick_even(list(range(20)), 8)[0] == 0 and len(pick_even([1, 2], 8)) == 2
