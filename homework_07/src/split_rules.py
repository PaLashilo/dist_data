"""Временное разбиение истории одного пользователя.

Правило округления записано здесь и больше нигде не дублируется.
Для n взаимодействий пользователя, упорядоченных по (timestamp, movieId, row_id):

    n_train = max(1, (n * 70) // 100)
    n_valid = (n * 15) // 100
    n_test = n - n_train - n_valid

Целочисленное деление — это floor. Двоичная дробь 0.70 не используется:
у части n произведение n * 0.70 в float64 чуть меньше целого, и floor
съехал бы на единицу. Остаток от 70% и 15% попадает в тест.
При n >= 1 в обучении остаётся хотя бы одна строка.
"""

from __future__ import annotations

from collections import defaultdict


def split_sizes(n: int) -> tuple[int, int, int]:
    if n < 0:
        raise ValueError(f"число строк не может быть отрицательным: {n}")
    if n == 0:
        return (0, 0, 0)
    n_train = max(1, (n * 70) // 100)
    n_valid = (n * 15) // 100
    if n_train + n_valid > n:
        n_valid = n - n_train
    n_test = n - n_train - n_valid
    return (n_train, n_valid, n_test)


def _sort_key(row: dict) -> tuple:
    return (row["timestamp"], row["movieId"], row.get("row_id", 0))


def label_interactions(rows: list[dict]) -> list[dict]:
    """Возвращает копии строк с полями split и rn. rn начинается с 1."""
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[int(row["userId"])].append(dict(row))

    labeled: list[dict] = []
    for items in grouped.values():
        items.sort(key=_sort_key)
        n_train, n_valid, _n_test = split_sizes(len(items))
        valid_end = n_train + n_valid
        for index, item in enumerate(items, start=1):
            if index <= n_train:
                item["split"] = "train"
            elif index <= valid_end:
                item["split"] = "valid"
            else:
                item["split"] = "test"
            item["rn"] = index
            labeled.append(item)
    return labeled


def split_invariants(rows: list[dict]) -> dict:
    """Проверки задания 1 на уже размеченных или ещё сырых строках.

    Если поля split нет, разметка строится этой же функцией.
    """
    labeled = rows if rows and "split" in rows[0] else label_interactions(rows)
    by_user: dict[int, dict[str, list[dict]]] = defaultdict(lambda: {"train": [], "valid": [], "test": []})
    for row in labeled:
        by_user[int(row["userId"])][row["split"]].append(row)

    overlap = 0
    order_train_valid = 0
    order_valid_test = 0
    order_train_test = 0
    size_mismatch = 0
    users_without_valid = 0
    users_without_test = 0
    checked_train_valid = 0
    checked_valid_test = 0
    equal_boundary_train_valid = 0

    for user_id, parts in by_user.items():
        train_rows = parts["train"]
        valid_rows = parts["valid"]
        test_rows = parts["test"]
        n = len(train_rows) + len(valid_rows) + len(test_rows)
        expected = split_sizes(n)
        if (len(train_rows), len(valid_rows), len(test_rows)) != expected:
            size_mismatch += 1
        if not valid_rows:
            users_without_valid += 1
        if not test_rows:
            users_without_test += 1

        identities = []
        for name in ("train", "valid", "test"):
            for row in parts[name]:
                identities.append((user_id, row.get("row_id", row["rn"]), name))
        identity_keys = [item[1] for item in identities]
        if len(identity_keys) != len(set(identity_keys)):
            overlap += 1

        if train_rows and valid_rows:
            checked_train_valid += 1
            train_max = max(row["timestamp"] for row in train_rows)
            valid_min = min(row["timestamp"] for row in valid_rows)
            if train_max > valid_min:
                order_train_valid += 1
            if train_max == valid_min:
                equal_boundary_train_valid += 1
        if valid_rows and test_rows:
            checked_valid_test += 1
            valid_max = max(row["timestamp"] for row in valid_rows)
            test_min = min(row["timestamp"] for row in test_rows)
            if valid_max > test_min:
                order_valid_test += 1
        if train_rows and test_rows:
            train_max = max(row["timestamp"] for row in train_rows)
            test_min = min(row["timestamp"] for row in test_rows)
            if train_max > test_min:
                order_train_test += 1

    return {
        "n_rows_in": len(rows) if rows and "split" not in rows[0] else len(labeled),
        "n_rows_labeled": len(labeled),
        "rows_conserved": len(labeled) == (len(rows) if rows and "split" not in rows[0] else len(labeled)),
        "users_with_overlapping_row_ids": overlap,
        "users_with_train_after_valid": order_train_valid,
        "users_with_valid_after_test": order_valid_test,
        "users_with_train_after_test": order_train_test,
        "users_with_size_mismatch": size_mismatch,
        "users_without_valid": users_without_valid,
        "users_without_test": users_without_test,
        "users_checked_train_valid": checked_train_valid,
        "users_checked_valid_test": checked_valid_test,
        "users_with_equal_train_valid_timestamp": equal_boundary_train_valid,
        "passed": overlap == 0
        and order_train_valid == 0
        and order_valid_test == 0
        and order_train_test == 0
        and size_mismatch == 0
        and len(labeled) == (len(rows) if not rows or "split" not in rows[0] else len(labeled)),
    }
