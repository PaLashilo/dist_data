"""Популярность, ничья score и склейка короткого списка ALS."""

from src.ranking import als_top_k, hybrid_top_k, order_popular_movies, popularity_top_k


def test_popularity_uses_count_then_average_and_drops_a_single_high_rating():
    stats = [
        {"movieId": 1, "rating_count": 5, "avg_rating": 3.0},
        {"movieId": 2, "rating_count": 5, "avg_rating": 4.0},
        {"movieId": 3, "rating_count": 10, "avg_rating": 1.0},
        {"movieId": 4, "rating_count": 1, "avg_rating": 5.0},
        {"movieId": 8, "rating_count": 4, "avg_rating": 3.5},
        {"movieId": 2, "rating_count": 4, "avg_rating": 3.5},
    ]
    # Последние две строки — отдельная проверка ничьи, их нельзя смешивать с первыми.
    ordered = order_popular_movies(stats[:4], min_ratings=2)
    assert [row["movieId"] for row in ordered] == [3, 2, 1]
    tied = order_popular_movies(
        [
            {"movieId": 8, "rating_count": 4, "avg_rating": 3.5},
            {"movieId": 2, "rating_count": 4, "avg_rating": 3.5},
        ],
        min_ratings=1,
    )
    assert [row["movieId"] for row in tied] == [2, 8]


def test_seen_movie_is_removed_and_equal_scores_follow_movie_id():
    candidates = [(10, 5.0), (12, 4.0), (3, 4.0), (11, 4.0), (9, 1.0)]
    ranked = als_top_k(candidates, seen={10}, k=10)
    assert [movie_id for movie_id, _rank, _score in ranked] == [3, 11, 12, 9]
    assert [rank for _movie, rank, _score in ranked] == [1, 2, 3, 4]
    again = als_top_k(list(reversed(candidates)), seen={10}, k=10)
    assert again == ranked
    short = als_top_k(candidates, seen={10, 12, 3, 11}, k=10)
    assert [movie_id for movie_id, _rank, _score in short] == [9]
    assert short[0][1] == 1


def test_hybrid_keeps_als_order_and_fills_unknown_user_from_popularity():
    popularity = [(10, 5.0), (3, 4.0), (8, 3.0), (9, 2.0), (7, 1.0)]
    filled = hybrid_top_k([(3, 0.2), (11, 0.1)], seen={10}, popularity=popularity, k=4)
    assert [item[0] for item in filled] == [3, 11, 8, 9]
    assert [item[1] for item in filled] == [1, 2, 3, 4]
    assert [item[3] for item in filled] == ["als", "als", "popularity", "popularity"]
    # Низкий score ALS остаётся впереди более высокого среднего рейтинга.
    assert filled[0][2] == 0.2
    assert filled[2][2] == 3.0
    unknown = hybrid_top_k([], seen=set(), popularity=popularity, k=3)
    assert [item[0] for item in unknown] == [10, 3, 8]
    assert all(item[3] == "popularity" for item in unknown)
    known = popularity_top_k(seen={10, 3}, popularity=popularity, k=2)
    assert [item[0] for item in known] == [8, 9]
