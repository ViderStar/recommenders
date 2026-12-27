# Copyright (c) Recommenders contributors.
# Licensed under the MIT License.

import numpy as np
import pandas as pd
import pytest

from recommenders.evaluation.python_evaluation import (
    average_percentage_of_long_tail_items,
    average_recommendation_popularity,
    gini_index,
    popularity_lift,
)
from recommenders.utils.constants import DEFAULT_ITEM_COL, DEFAULT_USER_COL


def _df(pairs):
    return pd.DataFrame(pairs, columns=[DEFAULT_USER_COL, DEFAULT_ITEM_COL])


@pytest.fixture
def train_df():
    # Item popularity: {1: 5, 2: 3, 3: 1, 4: 1}. The short head is {1, 2}: 8 of 10 interactions.
    # fmt: off
    return _df([(1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (1, 2), (2, 2), (3, 2), (4, 3), (5, 4)])
    # fmt: on


@pytest.fixture
def reco_df():
    # Lists of different lengths, item 5 is not in train_df
    return _df([(1, 3), (1, 4), (2, 3), (4, 2), (4, 5)])


def test_average_recommendation_popularity(train_df, reco_df):
    # Per user: (1 + 1) / 2, 1, (3 + 0) / 2
    assert average_recommendation_popularity(train_df, reco_df) == pytest.approx(7 / 6)


def test_average_percentage_of_long_tail_items(train_df, reco_df):
    # Per user: 1, 1, 1/2
    actual = average_percentage_of_long_tail_items(train_df, reco_df)
    assert actual == pytest.approx(5 / 6)
    # The short head is {1}: 5 of 10 interactions
    actual = average_percentage_of_long_tail_items(
        train_df, reco_df, short_head_share=0.5
    )
    assert actual == pytest.approx(1)


def test_long_tail_ties_do_not_depend_on_row_order():
    # Item popularity: {1: 6, 2: 3, 3: 3}. Items 2 and 3 tie for the end of the short head.
    train_df = _df(
        [(u, 1) for u in range(6)] + [(u, i) for i in (2, 3) for u in range(3)]
    )
    for df in (train_df, train_df.iloc[::-1]):
        for item in (2, 3):
            assert average_percentage_of_long_tail_items(df, _df([(9, item)])) == 0


def test_popularity_lift(train_df, reco_df):
    # GAP of histories: (4 + 4 + 3) / 3, GAP of recommendations: 7 / 6
    assert popularity_lift(train_df, reco_df) == pytest.approx(-15 / 22)
    # One group of users
    group_df = reco_df[reco_df[DEFAULT_USER_COL] == 4]
    assert popularity_lift(train_df, group_df) == pytest.approx(-0.5)
    # A user without history is ignored
    unknown_df = pd.concat([group_df, _df([(9, 1)])])
    assert popularity_lift(train_df, unknown_df) == pytest.approx(-0.5)
    # Popular items for a user with a niche history: popularity of item 3 becomes 2
    niche_df = pd.concat([train_df, _df([(6, 3)])])
    assert popularity_lift(niche_df, _df([(6, 1)])) == pytest.approx(1.5)


def test_gini_index(train_df, reco_df):
    # Recommendations of items 1 to 5: [0, 1, 2, 1, 1]
    assert gini_index(train_df, reco_df) == pytest.approx(0.4)
    # All items are recommended equally often
    assert gini_index(train_df, _df([(6, 1), (6, 2), (7, 3), (7, 4)])) == 0
    # A single item is always recommended
    assert gini_index(train_df, _df([(6, 1), (7, 1)])) == pytest.approx(1)


@pytest.mark.parametrize(
    "metric",
    [
        average_recommendation_popularity,
        average_percentage_of_long_tail_items,
        popularity_lift,
        gini_index,
    ],
)
def test_popularity_bias_input(train_df, reco_df, metric):
    assert np.isnan(metric(train_df, reco_df.iloc[:0]))
    with pytest.raises(ValueError):
        metric(train_df, reco_df.drop(columns=DEFAULT_ITEM_COL))
    with pytest.raises(Exception, match="already"):
        metric(train_df, train_df)
