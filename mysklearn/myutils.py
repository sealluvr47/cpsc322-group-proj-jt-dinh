import csv
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_euclidean_distance(p1,p2):
    result = 0

    for index in range(len(p1)):
        difference = p1[index] - p2[index]
        result += difference ** 2
    return result ** 0.5
def normalize_train_test(X_train_knn, X_test_knn):
    # normalization
    minimums = []
    maximums = []
    for i in range(3):
        columns_values = []
        for row in X_train_knn:
            columns_values.append(row[i])
        minimums.append(min(columns_values))
        maximums.append(max(columns_values))

    # X_train normalization 
    X_train_normalized = []
    for row in X_train_knn:
        normalized_row = []
        for i in range(3): 
            difference = maximums[i] - minimums[i] # range 
            if difference == 0: # if the values are the same
                value = 0
            else: # expected case
                value = (row[i] - minimums[i]) / difference
            normalized_row.append(value) # update row with normalized value
        X_train_normalized.append(normalized_row) # same 
    # print("X_Train:", X_train_normalized)

    # X_test normalization
    X_test_normalized = []
    for row in X_test_knn:
        normalized_row = []
        for i in range(3):
            difference = maximums[i] - minimums[i]
            if difference == 0:
                value = 0
            else:
                value = (row[i] - minimums[i]) / difference
            normalized_row.append(value)
        X_test_normalized.append(normalized_row)
    # print("X_Test:", X_test_normalized)

    return X_train_normalized, X_test_normalized

# globals
header = []
attribute_domains = {}

def random_attribute_subset(attributes, F, rng):
    """Randomly select F available attributes without replacement."""

    # Make a copy to preserve the original attributes
    candidates = attributes.copy()

    # Randomly shuffle the available attributes
    rng.shuffle(candidates)

    # Select at most F attributes
    return candidates[:F]

# new funcs for PA7
def select_attribute(instances, attributes):
    # TODO: implement the general Enew algorithm for attribute selection
    # for each available attribute
    #     for each value in the attribute's domain
    #          calculate the entropy for the value's partition
    #     calculate the weighted average for the parition entropies
    # select that attribute with the smallest Enew entropy
    # for now, select an attribute randomly
    best_attribute = attributes[0]
    smallest_entropy = float('inf')

    for attribute in attributes:
        partitions = partition_instances(instances, attribute)
        e_new = 0.0

        for attribute_value in attribute_domains[attribute]:
            partition = partitions[attribute_value]
            weight = len(partition) / len(instances)
            entropy_partition = compute_entropy(partition)
            e_new += weight * entropy_partition

        if e_new < smallest_entropy:
            smallest_entropy = e_new
            best_attribute = attribute
    return best_attribute

   
def partition_instances(instances, attribute):
    # this is group by attribute domain (not values of attribute in instances)
    # Returns a dictionary: {attribute_value: [instances]}
    att_index = header.index(attribute)
    att_domain = attribute_domains[attribute]
    partitions = {}
    for att_value in att_domain: # "Junior" -> "Mid" -> "Senior"
        partitions[att_value] = []
        for instance in instances:
            if instance[att_index] == att_value:
                partitions[att_value].append(instance)

    return partitions

def all_same_class(instances):
    # get the class label of the first instance.
    first_class = instances[0][-1]
    for instance in instances:
        # if any label differs, return False immediately.
        if instance[-1] != first_class:
            return False
        
    # if the loop completes without finding differences, return True.
    return True 

def tdidt(current_instances, available_attributes, F=None, rng=None):
    
    #    Recursively building a decision tree using the TDIDT algorithm.

    #     1. Select the best attribute to split on and create an "Attribute" node.
    #     2. For each value of the selected attribute:
    #         a. Create a "Value" subtree.
    #         b. If all instances in this partition have the same class:
    #             - Append a "Leaf" node
    #         c. If there are no more attributes to select:
    #             - Append a "Leaf" node (handle clash w/majority vote leaf node)
    #         d. If the partition is empty:
    #             - Append a "Leaf" node (backtrack and replace attribute node with majority vote leaf node)
    #         e. Otherwise:
    #             - Recursively build another "Attribute" subtree for this partition
    #               and append it to the "Value" subtree.
    #     3. Append each "Value" subtree to the current "Attribute" node.
    #     4. Return the current tree (nested list structure).

    

    # print("available attributes:", available_attributes)
    
    # select an attribute to split on
# Select candidate attributes
    if F is None:
        candidates = available_attributes
    else:
        if rng is None:
            rng = np.random.default_rng()

        candidates = random_attribute_subset(
        available_attributes, F, rng
    )

# Select the best candidate using entropy
    split_attribute = select_attribute(current_instances, candidates)
    # print("splitting on:", split_attribute)
    available_attributes.remove(split_attribute) # can't split on this attribute again in this subtree

    tree = ["Attribute", split_attribute]

    # group data by attribute domains (creates pairwise disjoint partitions)
    partitions = partition_instances(current_instances, split_attribute)
    # print("partitions:", partitions)
    
    # for each partition, repeat unless one of the following occurs (base case)
    for att_value in sorted(partitions.keys()): # process in alphabetical order
        att_partition = partitions[att_value]
        value_subtree = ["Value", att_value]

        #    CASE 1: all class labels of the partition are the same
        # => make a leaf node
        if len(att_partition) > 0 and all_same_class(att_partition):
            # #print("CASE 1")
            leaf = ["Leaf", att_partition[0][-1], len(att_partition), len(current_instances)]
            value_subtree.append(leaf)


        #    CASE 2: no more attributes to select (clash)
        # => handle clash w/majority vote leaf node
        elif len(att_partition) > 0 and len(available_attributes) == 0:
            #print("CASE 2")
            leaf = ["Leaf", majority_vote(att_partition), len(att_partition), len(current_instances)]
            value_subtree.append(leaf)

        #    CASE 3: no more instances to partition (empty partition)
        # => backtrack and replace attribute node with majority vote leaf node
        elif len(att_partition) == 0:
            # print("CASE 3")
            leaf = ["Leaf", majority_vote(current_instances), len(current_instances), None]
            return leaf

        else:
            subtree = tdidt(att_partition, available_attributes.copy(), F, rng)
            if subtree[0] == "Leaf" and subtree[3] is None:
                subtree[3] = len(current_instances)
            value_subtree.append(subtree)

        tree.append(value_subtree)
    return tree



def tdidt_predict(tree, instance):
    data_type = tree[0]

    # Base case: if this is a leaf, just return its class label
    if data_type == "Leaf":
        label = tree[1]
        return label
    
    # Recursive case:if we are here, this is an Attribute node
    attribute_name = tree[1]
    attribute_index = header.index(attribute_name)
    instance_value = instance[attribute_index]

    # Look for the matching value node
    for values in tree[2:]:
        value = values[1]
        subtree = values[2]
        
        if instance_value == value:
            return tdidt_predict(subtree, instance)

    # No branch for this value (never seen in training at this node):
    # fall back to the most common class among the leaves under this node
    return majority_leaf_label(tree)


def majority_leaf_label(tree):
    """Adds up the instance counts of every leaf under tree (leaf = ["Leaf", label, count, total])
    and returns the label with the largest total (ties go to the first label alphabetically).
    """
    counts = {}

    def collect(subtree):
        if subtree[0] == "Leaf":
            counts[subtree[1]] = counts.get(subtree[1], 0) + subtree[2]
        else: # Attribute node: visit each Value branch's subtree
            for value_subtree in subtree[2:]:
                collect(value_subtree[2])

    collect(tree)

    majority = None
    for label in sorted(counts):
        if majority is None or counts[label] > counts[majority]:
            majority = label
    return majority

# implemented funcs
def compute_entropy(instances):
    labels = {}
    entropy = 0.0

    if len(instances) == 0:
        return 0.0

    for i in instances:
        label = i[-1]
        if label in labels:
            labels[label] += 1
        else:
            labels[label] = 1
    for label in labels:
        p = labels[label] / len(instances)
        entropy -= p * math.log2(p)
    return entropy

def majority_vote(instances):
    labels = {}

    for i in instances:
        label = i[-1]
        if label in labels:
            labels[label] += 1
        else:
            labels[label] = 1

    labels_list = list(labels.keys())
    labels_list.sort()

    majority = labels_list[0]
    for label in labels_list:
        if labels[label] > labels[majority]:
            majority = label
    return majority


# ---------- data loading / cleaning ----------
def get_column(table, header, col_name):
    col_index = header.index(col_name)
    return [row[col_index] for row in table]


def get_frequencies(table, header, col_name):
    col = get_column(table, header, col_name)
    frequencies = {}

    for value in col:
        frequencies[value] = frequencies.get(value, 0) + 1 
    unique_col_values = sorted(frequencies)
    counts = []

    for val in unique_col_values:
        counts.append(frequencies[val])

    return unique_col_values, counts


def remove_missing_values(table, header, col_name):
    """Makes a new table that is a copy of the table parameter (without modifying the original
    table), but with rows removed from the table that have missing values in the column with
    label col_name

    Args:
        table (list of list): Data in 2D table format
        header (list of str): Column names corresponding to the table (in the same order)
        col_name (str): Represents the name of the column to check for missing values

    Returns:
        list of list: The new table with removed rows
    """

    clean_data = []

    index = header.index(col_name)
    for row in table:
        if row[index] != "":
            clean_data.append(row.copy())

    return clean_data


def load_data(filename):
    with open(filename, "r", newline='') as file: 
        reader = csv.reader(file)
        table = list(reader) 
        header = table.pop(0)
    
    return table, header


def fill_df_missing_values(df, fill_str="NA"):
    """Utility function
    """
    df_joined_as_list = df.values.tolist()
    for i, _ in enumerate(df_joined_as_list):
        for j, _ in enumerate(df_joined_as_list[i]):
            df_joined_as_list[i][j] = fill_str if pd.isnull(df_joined_as_list[i][j]) \
                else df_joined_as_list[i][j]
    return df_joined_as_list


def get_min_label_counts(y, label, n_splits):
    """Utility function
    """
    label_counts = sum([1 for yval in y if yval == label])
    min_test_label_count = label_counts // n_splits
    min_train_label_count = (n_splits - 1) * min_test_label_count
    return min_train_label_count, min_test_label_count


# ---------- charts ----------
def create_box_plot(groupings, labels, title, xlabel, ylabel):
    plt.figure()
    plt.boxplot(groupings)
    position = list(range(1, len(labels) + 1))

    plt.xticks(position, labels)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def bar_chart(x, y, title, xlabel, ylabel):
    plt.figure()

    positions = list(range(len(x)))
    plt.bar(positions, y)
    plt.xticks(positions, x, rotation = 15, ha ="right")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.grid(True)
    plt.show()


def create_histogram(data, title, xlabel, ylabel):
    plt.figure()
    plt.hist(data, bins=10, facecolor="blue", edgecolor="black") 
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def create_scatter_plot(x, y, title, xlabel, ylabel):
    plt.figure() 
    plt.scatter(x, y, marker="x", s=100, c="purple")
    plt.tight_layout() 
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()
