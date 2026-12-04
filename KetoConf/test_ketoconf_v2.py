
import numpy as np
import pandas as pd

from pathlib import Path

from run import (
    prepare,
    features,
    sacc,
    balanced_empirical,
    subject_max_conformal,
    calibration_quantile,
    missing_history_features,
    harm_fit,
    predict,
    ROOT
)


def test_dataset():

    d = prepare(ROOT/"data/peerj.txt")

    assert len(d) == 1212
    assert d.id.nunique() == 19

    assert not d.duplicated(
        ["id","time"]
    ).any()

    assert (d[["a","y"]] >= 0).all().all()

    print("PASS: Dataset integrity")

    return d


def test_features(d):

    x = features(d)

    assert x.shape == (len(d),6)
    assert np.isfinite(x).all()

    # Blood labels must not affect features.
    changed = d.copy()
    changed["y"] = 999

    np.testing.assert_array_equal(
        x, features(changed)
    )

    # Future breath readings must not
    # change earlier feature vectors.
    for subject, g in d.groupby("id"):

        indices = g.index.to_numpy()

        midpoint = len(indices)//2

        changed = d.copy()

        changed.loc[
            indices[midpoint:],"a"
        ] = 999

        np.testing.assert_allclose(
            x[indices[:midpoint]],
            features(changed)[indices[:midpoint]]
        )

    print("PASS: Causal features and label independence")


def test_splits(d):

    subjects = np.unique(d.id)

    for seed in [420,520,620,720,820]:

        for fold,s in enumerate(subjects):

            shuffled = np.random.default_rng(
                seed+fold
            ).permutation(
                subjects[subjects != s]
            )

            cal = set(shuffled[:10])
            train = set(shuffled[10:])
            test = {s}

            assert len(train) == 8
            assert len(cal) == 10

            assert not train & cal
            assert not train & test
            assert not cal & test

            assert len(train | cal | test) == 19

    print("PASS: All 95 subject-disjoint partitions")


def test_calibration():

    scores = np.arange(10,dtype=float)
    groups = np.arange(10)

    assert sacc(scores,groups) == 9

    assert balanced_empirical(
        scores,groups
    ) == 8

    assert subject_max_conformal(
        scores,groups
    ) == 9

    assert np.isinf(
        sacc(
            np.array([1.,2.]),
            np.array([1,2])
        )
    )

    assert np.isinf(
        subject_max_conformal(
            np.array([1.,2.]),
            np.array([1,2])
        )
    )

    for method in [
        "pooled",
        "balanced",
        "sacc",
        "subject_max"
    ]:

        q = calibration_quantile(
            scores,groups,method
        )

        assert q >= 0

    print("PASS: Calibration quantiles")


def test_missing_history(d):

    subject = d.id.iloc[0]

    test = np.flatnonzero(
        d.id.to_numpy() == subject
    )

    x = features(d)

    unchanged = missing_history_features(
        d,test,0,42
    )

    np.testing.assert_allclose(
        unchanged,x[test]
    )

    removed = missing_history_features(
        d,test,1,42
    )

    assert (removed[:,5] == 0).all()

    np.testing.assert_allclose(
        removed[:,0],
        x[test,0]
    )

    print("PASS: Missing-history simulation")


def test_harm_label_isolation(d):

    x = features(d)
    y = d.y.to_numpy()
    ids = d.id.to_numpy()

    subjects = np.unique(ids)

    train = np.flatnonzero(
        np.isin(ids,subjects[:8])
    )

    outside = np.flatnonzero(
        ~np.isin(ids,subjects[:8])
    )

    b1,c1,s1 = harm_fit(
        x,y,ids,train
    )

    changed = y.copy()
    changed[outside] = 999

    b2,c2,s2 = harm_fit(
        x,changed,ids,train
    )

    np.testing.assert_allclose(
        predict(b1,x[outside,:1]),
        predict(b2,x[outside,:1])
    )

    np.testing.assert_allclose(
        c1.predict(x[outside]),
        c2.predict(x[outside])
    )

    np.testing.assert_allclose(
        s1.predict(x[outside]),
        s2.predict(x[outside])
    )

    print("PASS: HARM training-label isolation")


def test_saved_predictions(d):

    p = pd.read_csv(
        "v2_ablation/predictions.csv"
    )

    assert p.method.nunique() == 23
    assert p.seed.nunique() == 5
    assert p.id.nunique() == 19

    assert len(p) == 1212*23*5

    assert not p.duplicated(
        ["seed","method","id","time"]
    ).any()

    counts = p.groupby(
        ["seed","method"]
    ).size()

    assert counts.eq(1212).all()

    reference = p.merge(
        d[["id","time","y"]],
        on=["id","time"],
        how="left",
        validate="many_to_one",
        suffixes=("_pred","_reference")
    )

    assert reference.y_reference.notna().all()

    np.testing.assert_allclose(
        reference.y_pred,
        reference.y_reference
    )

    assert np.isfinite(p.pred).all()

    assert (p.pred >= 0).all()
    assert (p.lo >= 0).all()
    assert (p.lo <= p.pred).all()
    assert (p.hi >= p.pred).all()

    expected = np.where(
        p.lo >= .5,
        1,
        np.where(p.hi < .5,0,-1)
    )

    np.testing.assert_array_equal(
        p.decision,expected
    )

    covered = (
        (p.y >= p.lo)
        & (p.y <= p.hi)
    )

    wrong_accepted = (
        (p.decision >= 0)
        & (p.decision != (p.y >= .5))
    )

    assert not (
        covered & wrong_accepted
    ).any()

    print("PASS: All saved predictions and SKI decisions")


if __name__ == "__main__":

    d = test_dataset()

    test_features(d)

    test_splits(d)

    test_calibration()

    test_missing_history(d)

    test_harm_label_isolation(d)

    test_saved_predictions(d)

    print("\nALL FINAL TESTS PASSED.")
