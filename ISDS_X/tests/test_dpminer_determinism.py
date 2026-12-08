from isdsx.core.dpminer import DPMinier


def test_topk_order_is_stable():
    db = [[1, 2, 3], [1, 2], [2, 3]]
    miner = DPMinier(db[:2], db[2:], "A")
    a = miner.topk(5, db)
    b = miner.topk(5, db)
    assert a == b
