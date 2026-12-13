import numpy as np
from mysklearn import myutils


def test_random_attribute_subset():
    attributes = ["att0", "att1", "att2", "att3"]
    rng = np.random.default_rng(42)

    subset = myutils.random_attribute_subset(
        attributes, 2, rng
    )

    # Check the number of selected attributes
    assert len(subset) == 2

    # Check that all selected attributes are valid
    assert all(att in attributes for att in subset)

    # Check that there are no duplicates
    assert len(set(subset)) == 2

    # Check that the original list is unchanged
    assert attributes == ["att0", "att1", "att2", "att3"]

    # Check when F exceeds available attributes
    subset = myutils.random_attribute_subset(
        attributes, 5, rng
    )

    assert set(subset) == set(attributes)

def test_tdidt_random_attributes():
    myutils.header = ["att0", "att1"]

    myutils.attribute_domains = {
        "att0": [0, 1],
        "att1": [0, 1]
    }

    instances = [
        [0, 0, "no"],
        [0, 1, "no"],
        [1, 0, "yes"],
        [1, 1, "yes"]
    ]

    attributes = ["att0", "att1"]

    # Find the expected random candidate
    rng = np.random.default_rng(42)
    candidates = myutils.random_attribute_subset(
        attributes, 1, rng
    )

    # Build a random decision tree using the same seed
    rng = np.random.default_rng(42)

    tree = myutils.tdidt(
        instances, attributes.copy(), F=1, rng=rng
    )

    # Check that the root uses the selected candidate
    assert tree[0] == "Attribute"
    assert tree[1] == candidates[0]

def test_tdidt_recursive_random_attributes(monkeypatch):
    myutils.header = ["att0", "att1"]

    myutils.attribute_domains = {
        "att0": [0, 1],
        "att1": [0, 1]
    }

    instances = [
        [0, 0, "no"],
        [0, 1, "yes"],
        [1, 0, "yes"],
        [1, 1, "no"]
    ]

    calls = []

    original = myutils.random_attribute_subset

    def track_subset(attributes, F, rng):
        calls.append(attributes.copy())
        return original(attributes, F, rng)

    monkeypatch.setattr(
        myutils, "random_attribute_subset", track_subset
    )

    rng = np.random.default_rng(42)

    myutils.tdidt(
        instances, ["att0", "att1"], F=1, rng=rng
    )

    # Random selection occurs at three decision nodes
    assert len(calls) == 3

    # Root has two available attributes
    assert len(calls[0]) == 2

    # Child nodes each have one remaining attribute
    assert len(calls[1]) == 1
    assert len(calls[2]) == 1

def test_normal_decision_tree():
    from mysklearn.myclassifiers import MyDecisionTreeClassifier

    # Create a small dataset where att0 determines the class label.
    # When att0 is 0, the class is "no".
    # When att0 is 1, the class is "yes".
    # The second attribute does not help separate the classes.
    X_train = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ]

    y_train = ["no", "no", "yes", "yes"]

    # Create a normal Decision Tree classifier.
    # Since F is not provided, TDIDT should consider all available attributes instead of a random subset.
    clf = MyDecisionTreeClassifier()
    clf.fit(X_train, y_train)

    # The root should be an Attribute node.
    assert clf.tree[0] == "Attribute"

    # att0 should be selected because it has the lowest entropy.
    # Splitting on att0 creates two groups with pure class labels.
    assert clf.tree[1] == "att0"

    # Predict the class labels of the training instances.
    y_predicted = clf.predict(X_train)

    # All predictions should match the actual class labels because att0 perfectly separates the two classes.
    assert y_predicted == y_train

    # This test checks that adding random attribute selection to TDIDT does not break the original Decision Tree.

def test_random_forest_fit():
    from mysklearn.myclassifiers import MyRandomForestClassifier

    # Create a small dataset with two attributes.
    # The first attribute determines the class label, while the second attribute adds some variation.
    X_train = [
        [0, 0],
        [0, 1],
        [0, 2],
        [0, 3],
        [1, 0],
        [1, 1],
        [1, 2],
        [1, 3]
    ]

    y_train = [
        "no", "no", "no", "no",
        "yes", "yes", "yes", "yes"
    ]

    # Generate 10 random decision trees.
    # Keep the 3 trees with the highest validation accuracy.
    # Consider 1 random attribute at each decision node.
    # Use a fixed seed so the results can be reproduced.
    clf = MyRandomForestClassifier(
        N=10, M=3, F=1, random_state=42
    )

    clf.fit(X_train, y_train)

    # The final forest should contain exactly M trees, not all N generated trees.
    assert len(clf.trees) == 3

    # Each selected tree should have a validation score.
    assert len(clf.validation_scores) == 3

    # Accuracy must be between 0 and 1.
    for score in clf.validation_scores:
        assert 0 <= score <= 1

    # The selected trees should be ordered from highest to lowest validation accuracy.
    assert clf.validation_scores == sorted(
        clf.validation_scores, reverse=True
    )

def test_random_forest_best_trees():
    from mysklearn.myclassifiers import MyRandomForestClassifier

    # Create a small dataset for testing.
    # The first attribute determines the class label.
    X_train = [
        [0, 0],
        [0, 1],
        [0, 2],
        [0, 3],
        [1, 0],
        [1, 1],
        [1, 2],
        [1, 3]
    ]

    y_train = [
        "no", "no", "no", "no",
        "yes", "yes", "yes", "yes"
    ]

    # Build 20 trees and keep the best 7.
    # Consider 2 random attributes at each split.
    # Use a fixed seed to get the same results each time.
    clf = MyRandomForestClassifier(
        N=20, M=7, F=2, random_state=42
    )

    clf.fit(X_train, y_train)

    # Make sure all 20 trees were evaluated.
    assert len(clf.all_validation_scores) == 20

    # Make sure only 7 trees were kept.
    assert len(clf.trees) == 7

    # Sort all scores from highest to lowest
    # and take the first 7 scores.
    expected_scores = sorted(
        clf.all_validation_scores, reverse=True
    )[:7]

    # Check that the selected scores are the 7 highest scores.
    # We want to keep the best trees, not just the first 7.
    assert clf.validation_scores == expected_scores

def test_random_forest_predict():
    from mysklearn.myclassifiers import MyRandomForestClassifier

    # Create a forest with 3 trees.
    clf = MyRandomForestClassifier(N=3, M=3, F=1)

    # Set the attribute name used by the trees.
    clf.header = ["att0"]

    # Create three simple trees with known predictions.
    # This allows us to test voting without training the trees.
    clf.trees = [
        ["Attribute", "att0",
            ["Value", 0, ["Leaf", 0, 2, 4]],
            ["Value", 1, ["Leaf", 1, 2, 4]]
        ],
        ["Attribute", "att0",
            ["Value", 0, ["Leaf", 0, 2, 4]],
            ["Value", 1, ["Leaf", 1, 2, 4]]
        ],
        ["Attribute", "att0",
            ["Value", 0, ["Leaf", 1, 2, 4]],
            ["Value", 1, ["Leaf", 0, 2, 4]]
        ]
    ]

    # Create two test instances.
    X_test = [[0], [1]]

    # For the first instance, the votes are 0, 0, 1.
    # The final prediction should be 0.
    #
    # For the second instance, the votes are 1, 1, 0.
    # The final prediction should be 1.
    expected = [0, 1]

    # Make sure the forest chooses the class with the most votes for each instance.
    assert clf.predict(X_test) == expected

def test_random_forest_complete():
    from mysklearn.myclassifiers import MyRandomForestClassifier

    # Create a small dataset where the first attribute determines the class label.
    X_train = [
        [0, 0], [0, 1], [0, 2], [0, 3],
        [1, 0], [1, 1], [1, 2], [1, 3]
    ] * 5

    y_train = [0, 0, 0, 0, 1, 1, 1, 1] * 5

    # Build 20 trees and keep the best 7.
    # Consider 2 random attributes at each split.
    clf = MyRandomForestClassifier(
        N=20, M=7, F=2, random_state=42
    )

    # Train the Random Forest.
    clf.fit(X_train, y_train)

    # Create test instances with known class labels.
    X_test = [[0, 1], [1, 2], [0, 3], [1, 0]]
    expected = [0, 1, 0, 1]

    # Make predictions using the selected trees.
    y_predicted = clf.predict(X_test)

    # Check that the predictions match the expected labels.
    assert y_predicted == expected

    # Train the forest again using the same seed.
    clf.fit(X_train, y_train)

    # Make sure the forest does not keep old trees.
    assert len(clf.trees) == 7

    # Check that we get the same predictions.
    assert clf.predict(X_test) == expected

def test_random_forest_tie():
    from mysklearn.myclassifiers import MyRandomForestClassifier

    # Create a forest with 2 trees.
    clf = MyRandomForestClassifier(N=2, M=2, F=1)
    clf.header = ["att0"]

    # One tree predicts 1 and the other predicts 0.
    clf.trees = [
        ["Leaf", 1, 2, 2],
        ["Leaf", 0, 2, 2]
    ]

    # Both classes receive one vote.
    # When there is a tie, choose the smaller class label.
    assert clf.predict([[0]]) == [0]