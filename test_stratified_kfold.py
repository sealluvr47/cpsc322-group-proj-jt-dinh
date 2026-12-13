from mysklearn import myevaluation


def test_stratified_kfold_split():
    X = [[i] for i in range(12)]
    y = [0] * 9 + [1] * 3

    folds = myevaluation.stratified_kfold_split(
        X, y, n_splits=3, random_state=42, shuffle=True
    )

    # Check the number of folds
    assert len(folds) == 3

    all_test_indices = []

    for train, test in folds:
        # Check training and testing sizes
        assert len(train) == 8
        assert len(test) == 4

        # Check class distribution
        test_labels = [y[i] for i in test]
        assert test_labels.count(0) == 3
        assert test_labels.count(1) == 1

        # Check that training and testing do not overlap
        assert len(set(train) & set(test)) == 0

        all_test_indices.extend(test)

    # Check that every instance is tested exactly once
    assert sorted(all_test_indices) == list(range(len(X)))

    # Check reproducibility
    folds_again = myevaluation.stratified_kfold_split(
        X, y, n_splits=3, random_state=42, shuffle=True
    )

    assert folds == folds_again