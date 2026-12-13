import copy
import math
import numpy as np
from mysklearn import myutils
from mysklearn import myevaluation


class MySimpleLinearRegressor:
    """
    
    A simple linear regression using the least squares method.
    
    Equation:
        y = slope * x + intercept
    
    Attributes:
        slope (float): Slope (m) of the line.
        intercept (float): Intercept (b) of the line.
    
    Notes:
        Loosely based on sklearn's LinearRegression:
            https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html
        Terminology: instance = sample = row and attribute = feature = column
    """
   
    def __init__(self, slope=None, intercept=None):
        
        """
        Initialize the regressor with optional slope and intercept.
        If not provided, they will be computed with fit().
        
        Args:
            slope (float): The slope (m) of the line. None if to be computed.
            intercept (float): The intercept (b) of the line. None if to be computed.
     
        """
        self.slope = slope
        self.intercept = intercept

    def fit(self, X_train, y_train):
        """
         Fits a simple linear regression line to X_train and y_train

        Args:
            X_train (list of list of numeric values): Each inner list represents a single sample with one feature.
            Shape: (n_train_samples, n_features)
            Example for 4 samples: [[1], [2], [3], [4]]

            y_train (list of numeric values): Target values corresponding to each sample in X_train.
            Shape: (n_train_samples,)
            Example: [2, 4, 6, 8]

        Notes:
        - In simple linear regression, each sample has only one feature (n_features = 1).
        - Think of X_train as a column of input values and y_train as a column of output values.
        - Using a "list of list" structure keeps the interface consistent with multi-feature datasets.

        """
        X_train = [x[0] for x in X_train] # convert 2D list with 1 col to 1D list
        self.slope, self.intercept = MySimpleLinearRegressor.compute_slope_intercept(X_train,
            y_train)

    def predict(self, X_test):
        """
        Predict values for test data.
        
        Args:
            X_test (list of list of numeric vals): Test samples. Shape = (n_test_samples, 1).
        
        Returns:
            list of numeric vals: Predicted target values.
        Raises:
            ValueError: If model is not yet fitted (slope or intercept is None)
        
        """
        if self.slope is None or self.intercept is None:
            raise ValueError("Model is not fitted yet. Call fit() before predict().")
        
        return [self.slope * x[0] + self.intercept for x in X_test]
    

    @staticmethod # decorator to denote this is a static (class-level) method
    def compute_slope_intercept(x, y):
        """
        Compute slope (m) and intercept (b) using least squares.
        This is strictly for **univariate regression** (1 predictor).

        Args:
            x (list of numeric vals): Feature values (1D list).
            y (list of numeric vals): Target values (1D list).
        
        Returns: 
            tuple:
                m (float): Slope of the line.
                b (float): Intercept of the line.

        """
        mean_x = np.mean(x)
        mean_y = np.mean(y)
        m = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(len(x))) \
            / sum((x[i] - mean_x) ** 2 for i in range(len(x)))
        # y = mx + b => y - mx
        b = mean_y - m * mean_x
        return m, b


class MySimpleLinearRegressionClassifier:
    """Represents a simple linear regression classifier that discretizes
        predictions from a simple linear regressor (see MySimpleLinearRegressor).

    Attributes:
        discretizer(function): a function that discretizes a numeric value into
            a string label. The function's signature is func(obj) -> obj
        regressor(MySimpleLinearRegressor): the underlying regression model that
            fits a line to x and y data

    Notes:
        Terminology: instance = sample = row and attribute = feature = column
    """

    def __init__(self, discretizer, regressor=None):
        """Initializer for MySimpleLinearClassifier.

        Args:
            discretizer(function): a function that discretizes a numeric value into
                a string label. The function's signature is func(obj) -> obj
            regressor(MySimpleLinearRegressor): the underlying regression model that
                fits a line to x and y data (None if to be created in fit())
        """
        self.discretizer = discretizer
        self.regressor = regressor

    def fit(self, X_train, y_train):
        """Fits a simple linear regression line to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples
        """
        self.regressor = MySimpleLinearRegressor() # create the regressor (predictor)
        self.regressor.fit(X_train, y_train)

    def predict(self, X_test):
        """Makes predictions for test samples in X_test by applying discretizer
            to the numeric predictions from regressor.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        predictions = self.regressor.predict(X_test) # get predictions

        y_predicted = [] 
        for prediction in predictions: 
            labels = self.discretizer(prediction) # checks for low/high
            y_predicted.append(labels)

        return y_predicted

class MyKNeighborsClassifier:
    """Represents a simple k nearest neighbors classifier.

    Attributes:
        n_neighbors(int): number of k neighbors
        X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples

    Notes:
        Loosely based on sklearn's KNeighborsClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
        Assumes data has been properly normalized before use.
    """
    def __init__(self, n_neighbors=3):
        """Initializer for MyKNeighborsClassifier.

        Args:
            n_neighbors(int): number of k neighbors
        """
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """Fits a kNN classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since kNN is a lazy learning algorithm, this method just stores X_train and y_train
        """
        self.X_train = X_train
        self.y_train = y_train

    def kneighbors(self, X_test):
        """Determines the k closes neighbors of each test instance.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            distances(list of list of float): 2D list of k nearest neighbor distances
                for each instance in X_test
            neighbor_indices(list of list of int): 2D list of k nearest neighbor
                indices in X_train (parallel to distances)
        """

        distances = []
        neighbors = []
        
        for point_to_test in X_test:
            distances.append([]) 
            neighbors.append([])
            x_y_pairs = []
            for index in range(len(self.X_train)): # while there are points to train, train and compute distances
                point_to_train = self.X_train[index]
                distance = myutils.compute_euclidean_distance(point_to_test, point_to_train) # compute distance from test point and training point 

                x_y_pairs.append([distance,index]) # update point values

            x_y_pairs.sort(key=lambda pair: pair[0]) # compares the distance in each pair

            # grabs closest points, adds them return list 
            for distance, index in x_y_pairs[:self.n_neighbors]:
                distances[-1].append(distance)
                neighbors[-1].append(index) 
        
        return distances, neighbors

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        distances, neighbors = self.kneighbors(X_test)
        y_predicted = []

        for neighbor in neighbors: # neighbor indexes
            labels = {}

            for index in neighbor: # count labels
                label = self.y_train[index]

                if label not in labels:
                    labels[label] = 0 # start
                labels[label] += 1 # add to 

            highest_count = 0
            most_common_label = None

            for label in labels: # visit each label
                if labels[label] > highest_count:
                    highest_count = labels[label] # save largest count
                    most_common_label = label # actual label

            y_predicted.append(most_common_label)
        return y_predicted
        

class MyDummyClassifier:
    """Represents a "dummy" classifier using the "most_frequent" strategy.
        The most_frequent strategy is a Zero-R classifier, meaning it ignores
        X_train and produces zero "rules" from it. Instead, it only uses
        y_train to see what the most frequent class label is. That is
        always the dummy classifier's prediction, regardless of X_test.

    Attributes:
        most_common_label(obj): whatever the most frequent class label in the
            y_train passed into fit()

    Notes:
        Loosely based on sklearn's DummyClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
    """
    def __init__(self):
        """Initializer for DummyClassifier.

        """
        self.most_common_label = None

    def fit(self, X_train, y_train):
        """Fits a dummy classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Zero-R only predicts the most frequent class label, this method
                only saves the most frequent class label.
        """
        labels = {}
        highest_count = 0
        for label in y_train: 
            if label not in labels:  
                labels[label] = 0
            labels[label] += 1
        for label in labels:
            if labels[label] > highest_count:
                highest_count = labels[label]
                self.most_common_label = label


    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        y_pred = []

        for point_to_test in X_test:
            y_pred.append(self.most_common_label)

        return y_pred


class MyNaiveBayesClassifier:
    """Represents a Naive Bayes classifier.

    Attributes:
        priors(YOU CHOOSE THE MOST APPROPRIATE TYPE): The prior probabilities computed for each
            label in the training set.
        conditionals(YOU CHOOSE THE MOST APPROPRIATE TYPE): The conditional probabilities computed for each
            attribute value/label pair in the training set.

    Notes:
        Loosely based on sklearn's Naive Bayes classifiers: https://scikit-learn.org/stable/modules/naive_bayes.html
        You may add additional instance attributes if you would like, just be sure to update this docstring
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyNaiveBayesClassifier.
        """
        self.priors = None
        self.conditionals = None

    def fit(self, X_train, y_train):
        """Fits a Naive Bayes classifier to X_train and y_train.

        Args:
            X_train(list of list of obj): The list of training instances (samples)
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Naive Bayes is an eager learning algorithm, this method computes the prior probabilities
                and the conditional probabilities for the training data.
            You are free to choose the most appropriate data structures for storing the priors
                and conditionals.
        """
        # count labels
        labels = {}
        for label in y_train:
            if label not in labels:
                labels[label] = 0
            labels[label] += 1

        # compute priors
        self.priors = {}
        total_samples = len(y_train)
        for label in labels:
            self.priors[label] = labels[label] / total_samples

        # find posssible attribute values for each feature
        number_of_features = len(X_train[0])
        attribute_values = []
        for column_index in range(number_of_features):
            values_in_column = []
            for row in X_train:
                value = row[column_index]
                if value not in values_in_column:
                    values_in_column.append(value)
            attribute_values.append(values_in_column)

        #compute conditionals
        self.conditionals = {}
        for label in labels:
            self.conditionals[label] = []

            for column_index in range(number_of_features):
                value_counts = {}
                for value in attribute_values[column_index]:
                    value_counts[value] = 0

                for row_index in range(len(X_train)):
                    if y_train[row_index] == label:
                        value = X_train[row_index][column_index]
                        value_counts[value] += 1

                value_probabilities = {}
                for value in value_counts:
                    value_probabilities[value] = value_counts[value] / labels[label]

                self.conditionals[label].append(value_probabilities)

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        y_predicted = []
        for test_instance in X_test:
            max_prob = -1
            predicted_label = None
            for label in self.priors:
                prob = self.priors[label]
                for i, value in enumerate(test_instance):
                    if value in self.conditionals[label][i]:
                        prob *= self.conditionals[label][i][value]
                if prob > max_prob:
                    max_prob = prob
                    predicted_label = label
            y_predicted.append(predicted_label)
        return y_predicted


class MyDecisionTreeClassifier:
    """Represents a decision tree classifier.

    Attributes:
        X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples
        tree(nested list): The extracted tree model.

    Notes:
        Loosely based on sklearn's DecisionTreeClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyDecisionTreeClassifier.
        """
        self.X_train = None
        self.y_train = None
        self.tree = None
        # adds
        self.header = None
        self.attribute_domains = None

    def fit(self, X_train, y_train):
        """Fits a decision tree classifier to X_train and y_train using the TDIDT
        (top down induction of decision tree) algorithm.

        Args:
            X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since TDIDT is an eager learning algorithm, this method builds a decision tree model
                from the training data.
            Build a decision tree using the nested list representation described in class.
            On a majority vote tie, choose first attribute value based on attribute domain ordering.
            Store the tree in the tree attribute.
            Use attribute indexes to construct default attribute names (e.g. "att0", "att1", ...).
        """
        self.X_train = X_train
        self.y_train = y_train

        header = []
        for i in range(len(X_train[0])):
            header.append("att" + str(i))
        self.header = header

        attribute_domains = {}
        for i in range(len(X_train[0])):
            att_values = set()
            for row in X_train:
                att_values.add(row[i])
            attribute_domains[header[i]] = list(att_values)
            attribute_domains[header[i]].sort() 
        self.attribute_domains = attribute_domains

        train = []
        for i in range(len(X_train)):
            train.append(X_train[i] + [y_train[i]])
        myutils.header = self.header
        myutils.attribute_domains = self.attribute_domains
        self.tree  = myutils.tdidt(train, header.copy())

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        myutils.header = self.header
        y_predicted = []
        for instance in X_test:
            y_predicted.append(myutils.tdidt_predict(self.tree, instance))
        return y_predicted

class MyRandomForestClassifier:
    """Random Forest classifier using randomized decision trees."""

    def __init__(self, N=20, M=7, F=2, random_state=None):

        # N is the total number of trees to generate.
        # M is the number of best trees to keep.
        # F is the number of random candidate attributes considered at each decision node.
        self.N = N
        self.M = M
        self.F = F
        self.random_state = random_state

        # Store the selected trees and their validation scores.
        self.trees = []
        self.validation_scores = []

        # Store all validation scores for comparison.
        self.all_validation_scores = []

        self.header = None

    def fit(self, X_train, y_train):
        """Build N random trees and keep the M most accurate trees."""

        # Check that the parameters are valid.
        if not 1 <= self.M <= self.N:
            raise ValueError("M must be between 1 and N")

        if self.F < 1:
            raise ValueError("F must be at least 1")

        if len(X_train) < 2:
            raise ValueError("At least two training instances are required")

        # Reset the forest so calling fit again does not  keep trees from a previous training session.
        self.trees = []
        self.validation_scores = []
        self.all_validation_scores = []

        # Create a random generator for reproducible results.
        rng = np.random.default_rng(self.random_state)

        # Create attribute names based on column positions.
        self.header = [
            "att" + str(i)
            for i in range(len(X_train[0]))
        ]

        # Store each generated tree with its validation accuracy.
        candidates = []

        # Generate N randomized decision trees.
        for i in range(self.N):

            # Generate a different seed for each bootstrap sample.
            # This allows each tree to learn from different data.
            while True:
                seed = int(rng.integers(0, 2**32))

                X_sample, X_validation, y_sample, y_validation = (
                    myevaluation.bootstrap_sample(
                        X_train, y_train, random_state=seed
                    )
                )

                # Make sure there are validation instances.
                # Without them, we cannot calculate accuracy.
                if len(X_validation) > 0:
                    break

            # Find the possible values of each attribute
            # Using only the current bootstrap training sample.
            attribute_domains = {}

            for j in range(len(self.header)):
                values = set()

                for row in X_sample:
                    values.add(row[j])

                attribute_domains[self.header[j]] = sorted(values)

            # Combine the training attributes and class labels
            # Because TDIDT expects the label at the end of each row.
            train = []

            for j in range(len(X_sample)):
                train.append(X_sample[j] + [y_sample[j]])

            # Set the header and domains for the TDIDT algorithm.
            myutils.header = self.header
            myutils.attribute_domains = attribute_domains

            # Build a randomized decision tree.
            # At each node, TDIDT considers up to F random attributes and selects the one with lowest entropy.
            tree = myutils.tdidt(
                train, self.header.copy(), self.F, rng
            )

            # Evaluate this tree using the out-of-bag instances.
            # These instances were not selected for its training set.
            y_predicted = []

            for instance in X_validation:
                prediction = myutils.tdidt_predict(tree, instance)
                y_predicted.append(prediction)

            # Calculate how accurately this tree predicts its validation instances.
            accuracy = myevaluation.accuracy_score(
                y_validation, y_predicted
            )

            # Store the tree and its validation accuracy.
            candidates.append((accuracy, tree))
            self.all_validation_scores.append(accuracy)

        # Sort the trees from highest to lowest validation accuracy.
        candidates.sort(key=lambda item: item[0], reverse=True)

        # Keep only the M most accurate trees.
        # These trees will form the final Random Forest.
        for accuracy, tree in candidates[:self.M]:
            self.trees.append(tree)
            self.validation_scores.append(accuracy)

    def predict(self, X_test):
        """Predict class labels using majority voting."""

        # Make sure the forest has trees before making predictions.
        if len(self.trees) == 0:
            raise ValueError("Random Forest has not been trained")

        # Set the attribute names so TDIDT can find the correct column in each test instance.
        myutils.header = self.header

        y_predicted = []

        for instance in X_test:
 
            votes = {}

            # Each tree makes one prediction for this instance.
            for tree in self.trees:
                prediction = myutils.tdidt_predict(tree, instance)

                # Add one vote to the predicted class.
                if prediction not in votes:
                    votes[prediction] = 0

                votes[prediction] += 1

            # Choose the class with the most votes.
            # If two classes have the same number of votes, choose the first class in sorted order.
            predicted_label = max(sorted(votes), key=votes.get)

            y_predicted.append(predicted_label)

        return y_predicted