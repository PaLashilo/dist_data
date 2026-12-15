"""Границы 70/15/15 и временной порядок. Ожидания записаны в самих тестах."""

from src.split_rules import label_interactions, split_invariants, split_sizes


def test_split_sizes_match_the_integer_floor_rule():
    assert split_sizes(0) == (0, 0, 0)
    assert split_sizes(1) == (1, 0, 0)
    assert split_sizes(2) == (1, 0, 1)
    assert split_sizes(7) == (4, 1, 2)
    assert split_sizes(20) == (14, 3, 3)
    assert split_sizes(100) == (70, 15, 15)
    for n in range(0, 500):
        n_train, n_valid, n_test = split_sizes(n)
        assert n_train + n_valid + n_test == n
        if n:
            assert n_train >= 1
            assert n_valid >= 0
            assert n_test >= 0


def test_equal_timestamp_uses_movie_id_and_keeps_time_order():
    rows = [
        {"userId": 1, "movieId": 5, "timestamp": 10, "rating": 4.0, "row_id": 1},
        {"userId": 1, "movieId": 2, "timestamp": 10, "rating": 5.0, "row_id": 2},
        {"userId": 2, "movieId": 1, "timestamp": 3, "rating": 4.0, "row_id": 3},
        {"userId": 2, "movieId": 2, "timestamp": 4, "rating": 5.0, "row_id": 4},
        {"userId": 2, "movieId": 3, "timestamp": 5, "rating": 3.0, "row_id": 5},
        {"userId": 2, "movieId": 4, "timestamp": 6, "rating": 5.0, "row_id": 6},
        {"userId": 2, "movieId": 5, "timestamp": 7, "rating": 5.0, "row_id": 7},
        {"userId": 2, "movieId": 6, "timestamp": 8, "rating": 5.0, "row_id": 8},
        {"userId": 2, "movieId": 7, "timestamp": 9, "rating": 5.0, "row_id": 9},
    ]
    labeled = label_interactions(rows)
    user1 = [row for row in labeled if row["userId"] == 1]
    assert [row["movieId"] for row in user1] == [2, 5]
    assert [row["split"] for row in user1] == ["train", "test"]
    checks = split_invariants(rows)
    assert checks["passed"] is True
    assert checks["users_without_valid"] == 1
    assert checks["n_rows_labeled"] == len(rows)
    assert checks["users_with_equal_train_valid_timestamp"] == 0


def test_parts_do_not_overlap_and_counts_are_conserved():
    rows = []
    for user_id in range(1, 6):
        for offset in range(20):
            rows.append(
                {
                    "userId": user_id,
                    "movieId": offset + 1,
                    "timestamp": 1000 + offset,
                    "rating": 4.0,
                    "row_id": user_id * 100 + offset,
                }
            )
    labeled = label_interactions(rows)
    assert len(labeled) == len(rows)
    seen = set()
    for row in labeled:
        key = (row["userId"], row["row_id"])
        assert key not in seen
        seen.add(key)
    checks = split_invariants(rows)
    assert checks["passed"] is True
    assert checks["users_without_valid"] == 0
    assert checks["users_without_test"] == 0
