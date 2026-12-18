# pylint: skip-file
import os
import copy
import pandas as pd
import numpy as np
from scipy import stats
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
from mysklearn import myutils
from mysklearn.mypytable import MyPyTable
from mysklearn.myclassifiers import MySimpleLinearRegressor
from mysklearn.myclassifiers import MySimpleLinearRegressionClassifier, MyKNeighborsClassifier, MyDummyClassifier
from mysklearn import myevaluation
from mysklearn.myclassifiers import MyNaiveBayesClassifier
from mysklearn.myclassifiers import MyDecisionTreeClassifier
from mysklearn.myclassifiers import MyRandomForestClassifier
from mysklearn import myevaluation


header = ["id", "a", "b", "c"]

data = [["ID001", "1", "-5.5", 1.7],
            ["ID002", "A", "2.2", 1.0]]

data_as_numeric = [["ID001", 1, -5.5, 1.7],
            ["ID002", "A", 2.2, 1.0]]

header_dups = ["id", "a", "b"]

data_dups = [["ID001", "A", 1.0],
            ["ID002", "B", 1.5],
            ["ID003", "A", 1.0],
            ["ID002", "A", 1.5],
            ["ID004", "C", 1.0],
            ["ID005", "C", 1.0],
            ["ID006", "D", 1.0],
            ["ID007", "A", 2.0],
            ["ID008", "C", 1.0]]

data_dups_dropped = [["ID001", "A", 1.0],
            ["ID002", "B", 1.5],
            ["ID002", "A", 1.5],
            ["ID004", "C", 1.0],
            ["ID006", "D", 1.0],
            ["ID007", "A", 2.0]]

header_stats = ["a", "b", "c"]

data_stats = [[1.0, 2.0, 3.0],
                [2.5, 2.0, 1.0],
                [0.0, -1.0, 1.0],
                [-2.0, 0.5, 0.0]]

header_left = ["Product", "Price"]

data_left = [["Potatoes", 3.0],
                ["Avacodos", 4.0],
                ["Kiwis", 2.0],
                ["Onions", 1.0],
                ["Melons", 5.0],
                ["Oranges", 5.0],
                ["Tomatoes", 6.0]]

header_right = ["Product", "Quantity"]

data_right = [["Potatoes", 45.0],
                ["Avacodos", 63.0],
                ["Kiwis", 19.0],
                ["Onions", 20.0],
                ["Melons", 66.0],
                ["Broccoli", 27.0],
                ["Squash", 92.0]]

header_car_left = ["SaleId","EmployeeId","CarName","ModelYear","Amt"]

data_car_left = [[555.0,12.0,"ford pinto",75.0,3076.0],
                [556.0,12.0,"toyota corolla",75.0,2611.0],
                [998.0,13.0,"toyota corolla",75.0,2800.0],
                [999.0,12.0,"toyota corolla",76.0,2989.0]]

header_car_right = ["CarName","ModelYear","MSRP"]

data_car_right = [["ford pinto",75.0,2769.0],
                    ["toyota corolla",75.0,2711.0],
                    ["ford pinto",76.0,3025.0],
                    ["toyota corolla",77.0,2789.0]]

header_car_left_long = ["SaleId","EmployeeId","CarName","ModelYear","Amt"]

data_car_left_long = [[555.0,12.0,"ford pinto",75.0,3076.0],
    [556.0,12.0,"toyota truck",79.0,2989.0],
    [557.0,12.0,"toyota corolla",75.0,2611.0],
    [996.0,13.0,"toyota corolla",75.0,2800.0],
    [997.0,12.0,"toyota corolla",76.0,2989.0],
    [998.0,12.0,"ford pinto",74.0,2989.0],
    [999.0,12.0,"ford mustang",77.0,2989.0]]

header_car_right_long = ["CarName","ModelYear","MSRP"]

data_car_right_long = [["honda accord",75.0,2789.0],
    ["ford pinto",75.0,2769.0],
    ["toyota corolla",75.0,2711.0],
    ["ford pinto",76.0,3025.0],
    ["toyota corolla",77.0,2789.0],
    ["range rover",70.0,3333.0],
    ["ford pinto",73.0,2567.0],
    ["toyota corolla",75.0,2999.0]]

data_car_left_extra_long = [[555.0,12.0,"ford pinto",75.0,3076.0],
    [556.0,12.0,"toyota truck",79.0,2989.0],
    [557.0,12.0,"toyota corolla",75.0,2611.0],
    [996.0,13.0,"toyota corolla",75.0,2800.0],
    [997.0,12.0,"toyota corolla",76.0,2989.0],
    [998.0,12.0,"ford pinto",74.0,2989.0],
    [999.0,12.0,"ford mustang",77.0,2989.0],
    [1000.0,11.0,"amc ambassador sst",72.0,3902.0]]

data_car_right_extra_long = [["honda accord",75.0,2789.0],
    ["ford pinto",75.0,2769.0],
    ["toyota corolla",75.0,2711.0],
    ["ford pinto",76.0,3025.0],
    ["toyota corolla",77.0,2789.0],
    ["range rover",70.0,3333.0],
    ["ford pinto",73.0,2567.0],
    ["toyota corolla",75.0,2999.0],
    ["amc ambassador sst",72.0,3000.0]]

header_NAs = ["id", "a", "b"]

data_NAs = [["ID001", "A", 3.5],
            ["ID002", "B", "NA"],
            ["ID003", "C", 1.0],
            ["ID004", "D", 1.5]]

header_NAs2 = ["id", "a", "b", "c"]

data_NAs2 = [["ID001", 3.5, 5, 1.1],
            ["ID002", 2.2, 7, -5.3],
            ["ID003", 1.0, "NA", 20.20],
            ["ID004", "NA", -5, 100.101],
            ["ID005", 1.4, 5, "NA"],
            ["ID006", "NA", 50, 0.5]]

def fill_df_missing_values(df, fill_str="NA"):
    df_joined_as_list = df.values.tolist()
    for i, _ in enumerate(df_joined_as_list):
        for j, _ in enumerate(df_joined_as_list[i]):
            df_joined_as_list[i][j] = fill_str if pd.isnull(df_joined_as_list[i][j]) \
                else df_joined_as_list[i][j]
    return df_joined_as_list

def check_same_lists_regardless_of_order(list1, list2):
    assert len(list1) == len(list2)
    for item in list1:
        assert item in list2
        list2.remove(item)
    assert len(list2) == 0
    return True

def discretizer(y):
    if y >= 100:
        return "high"
    else: 
        return "low"

def check_folds(n, n_splits, folds, folds_solution):
    all_test_indices = []
    all_train_indices = []
    all_train_indices_solution = []
    all_test_indices_solution = []
    for i in range(n_splits):
        curr_fold = folds[i]
        curr_train_indexes, curr_test_indexes = curr_fold
        all_indices_in_fold = curr_train_indexes + curr_test_indexes
        assert len(all_indices_in_fold) == n
        for index in range(n):
            assert index in all_indices_in_fold
        all_test_indices.extend(curr_test_indexes)
        all_train_indices.extend(curr_train_indexes)

        curr_fold_solution = folds_solution[i]
        curr_train_indexes_solution, curr_test_indexes_solution = curr_fold_solution
        all_train_indices_solution.extend(curr_train_indexes_solution)
        all_test_indices_solution.extend(curr_test_indexes_solution)

    assert len(all_test_indices) == n
    for index in range(n):
        assert index in all_indices_in_fold
    all_test_indices.sort()
    all_test_indices_solution.sort()
    assert all_test_indices == all_test_indices_solution

    all_train_indices.sort()
    all_train_indices_solution.sort()
    assert all_train_indices == all_train_indices_solution

def get_min_label_counts(y, label, n_splits):
    label_counts = sum([1 for yval in y if yval == label])
    min_test_label_count = label_counts // n_splits
    min_train_label_count = (n_splits - 1) * min_test_label_count
    return min_train_label_count, min_test_label_count

win_lose_y_true = ["win"] * 20 + ["lose"] * 20

win_lose_y_pred = ["win"] * 18 + ["lose"] * 2 + ["win"] * 12 + ["lose"] * 8

P = 60

N = 40

pos_neg_y_true = ["+"] * P + ["-"] * N

pos_neg_perfect_classifier_y_pred = ["+"] * P + ["-"] * N

pos_neg_worst_possible_classifier_y_pred = ["-"] * P + ["+"] * N

pos_neg_ultra_liberal_classifier_y_pred = ["+"] * (P + N)

pos_neg_ultra_conservative_classifier_y_pred = ["-"] * (P + N)

header_inclass_example = ["att1", "att2"]

X_train_inclass_example = [
    [1, 5],
    [2, 6],
    [1, 5],
    [1, 5],
    [1, 6],
    [2, 6],
    [1, 5],
    [1, 6]
]

y_train_inclass_example = ["yes", "yes", "no", "no", "yes", "no", "yes", "yes"]

header_iphone = ["standing", "job_status", "credit_rating"]

X_train_iphone = [
    [1, 3, "fair"],
    [1, 3, "excellent"],
    [2, 3, "fair"],
    [2, 2, "fair"],
    [2, 1, "fair"],
    [2, 1, "excellent"],
    [2, 1, "excellent"],
    [1, 2, "fair"],
    [1, 1, "fair"],
    [2, 2, "fair"],
    [1, 2, "excellent"],
    [2, 2, "excellent"],
    [2, 3, "fair"],
    [2, 2, "excellent"],
    [2, 3, "fair"]
]

y_train_iphone = ["no", "no", "yes", "yes", "yes", "no", "yes", "no", "yes", "yes", "yes", "yes", "yes", "no", "yes"]

header_train = ["day", "season", "wind", "rain"]

X_train_train = [
    ["weekday", "spring", "none", "none"],
    ["weekday", "winter", "none", "slight"],
    ["weekday", "winter", "none", "slight"],
    ["weekday", "winter", "high", "heavy"],
    ["saturday", "summer", "normal", "none"],
    ["weekday", "autumn", "normal", "none"],
    ["holiday", "summer", "high", "slight"],
    ["sunday", "summer", "normal", "none"],
    ["weekday", "winter", "high", "heavy"],
    ["weekday", "summer", "none", "slight"],
    ["saturday", "spring", "high", "heavy"],
    ["weekday", "summer", "high", "slight"],
    ["saturday", "winter", "normal", "none"],
    ["weekday", "summer", "high", "none"],
    ["weekday", "winter", "normal", "heavy"],
    ["saturday", "autumn", "high", "slight"],
    ["weekday", "autumn", "none", "heavy"],
    ["holiday", "spring", "normal", "slight"],
    ["weekday", "spring", "normal", "none"],
    ["weekday", "spring", "normal", "slight"]
]

y_train_train = ["on time", "on time", "on time", "late", "on time", "very late", "on time",
                 "on time", "very late", "on time", "cancelled", "on time", "late", "on time",
                 "very late", "on time", "on time", "on time", "on time", "on time"]

header_interview = ["level", "lang", "tweets", "phd", "interviewed_well"]

X_train_interview = [
    ["Senior", "Java", "no", "no"],
    ["Senior", "Java", "no", "yes"],
    ["Mid", "Python", "no", "no"],
    ["Junior", "Python", "no", "no"],
    ["Junior", "R", "yes", "no"],
    ["Junior", "R", "yes", "yes"],
    ["Mid", "R", "yes", "yes"],
    ["Senior", "Python", "no", "no"],
    ["Senior", "R", "yes", "no"],
    ["Junior", "Python", "yes", "no"],
    ["Senior", "Python", "yes", "yes"],
    ["Mid", "Python", "no", "yes"],
    ["Mid", "Java", "yes", "no"],
    ["Junior", "Python", "no", "yes"]
]

y_train_interview = ["False", "False", "True", "True", "True", "False", "True", "False", "True", "True", "True", "True", "True", "False"]

tree_interview = \
        ["Attribute", "att0",
            ["Value", "Junior", 
                ["Attribute", "att3",
                    ["Value", "no", 
                        ["Leaf", "True", 3, 5]
                    ],
                    ["Value", "yes", 
                        ["Leaf", "False", 2, 5]
                    ]
                ]
            ],
            ["Value", "Mid",
                ["Leaf", "True", 4, 14]
            ],
            ["Value", "Senior",
                ["Attribute", "att2",
                    ["Value", "no",
                        ["Leaf", "False", 3, 5]
                    ],
                    ["Value", "yes",
                        ["Leaf", "True", 2, 5]
                    ]
                ]
            ]
        ]

y_train_iphone = [
    "no", "no", "yes", "yes", "yes",
    "no", "yes", "no", "yes", "yes",
    "yes", "yes", "yes", "no", "yes"
]

tree_iphone = \
    ["Attribute", "att0",
        ["Value", 1,
            ["Attribute", "att1",
                ["Value", 1,
                    ["Leaf", "yes", 1, 5]
                ],
                ["Value", 2,
                    ["Attribute", "att2",
                        ["Value", "excellent",
                            ["Leaf", "yes", 1, 2]
                        ],
                        ["Value", "fair",
                            ["Leaf", "no", 1, 2]
                        ]
                    ]
                ],
                ["Value", 3,
                    ["Leaf", "no", 2, 5]
                ]
            ]
        ],
        ["Value", 2,
            ["Attribute", "att2",
                ["Value", "excellent",
                    ["Leaf", "no", 4, 10]
                ],
                ["Value", "fair",
                    ["Leaf", "yes", 6, 10]
                ]
            ]
        ]
    ]


# from PA1
def test_remove_missing_values():
    header = ["id", "first", "second", "third"]
    table = [["001", "1", "", ""],
             ["002", "", "2", ""]]
    cleaned_table = myutils.remove_missing_values(table, header, "id")
    assert cleaned_table == [["001", "1", "", ""],
                             ["002", "", "2", ""]]

    cleaned_table = myutils.remove_missing_values(table, header, "first")
    assert cleaned_table == [["001", "1", "", ""]]
    cleaned_table = myutils.remove_missing_values(table, header, "second")
    assert cleaned_table == [["002", "", "2", ""]]

    cleaned_table = myutils.remove_missing_values(table, header, "third")
    assert not cleaned_table


# from PA2
def test_get_shape():
    table = MyPyTable(header, data_as_numeric)

    shape = table.get_shape()
    assert shape[0] == len(data)
    assert shape[1] == len(header)

    table = MyPyTable([], [])
    assert len(table.column_names) == 0
    assert len(table.data) == 0


# from PA2
def test_get_column():
    table = MyPyTable(header, data_as_numeric)

    for i, col_label in enumerate(header):
        col = table.get_column(col_label)
        assert len(col) == len(data_as_numeric)

        for j, val in enumerate(col):
            assert val == data_as_numeric[j][i]

    table = MyPyTable(header, [])
    col = table.get_column("a")
    assert len(col) == 0


# from PA2
def test_convert_to_numeric():
    table = MyPyTable(header, data)
    table.convert_to_numeric()

    assert len(table.data) == len(data_as_numeric)
    assert table.data == data_as_numeric


# from PA2
def test_drop_rows():
    table = MyPyTable(header_dups, data_dups)
    rows_to_drop = [3]
    table.drop_rows(rows_to_drop)
    temp = data_dups.copy()
    temp.pop(3)
    assert table.data == temp

    table = MyPyTable(header_dups, data_dups)
    rows_to_drop = [2, 5, 8]
    table.drop_rows(rows_to_drop)
    assert table.data == data_dups_dropped

    table = MyPyTable(header_dups, data_dups)
    table.drop_rows([])
    assert table.data == data_dups


# from PA2
def test_load_from_file():
    fname = os.path.join("test", "dummy.csv")
    table = MyPyTable().load_from_file(fname)

    assert len(table.column_names) == len(header)
    assert len(table.data) == len(data_as_numeric)
    assert table.data == data_as_numeric


# from PA2
def test_save_to_file():
    fname = os.path.join("test", "dummy_out.csv")
    if os.path.exists(fname):
        os.remove(fname)
    table = MyPyTable(header, data_as_numeric)

    table.save_to_file(fname)
    with open(fname, "r", encoding="utf-8") as infile:
        lines = infile.readlines()
        assert len(lines) == len(data_as_numeric) + 1
        assert lines == ['id,a,b,c\n', 'ID001,1,-5.5,1.7\n', 'ID002,A,2.2,1.0\n']


# from PA2
def test_find_duplicates():
    table = MyPyTable(header_dups, data_dups)

    row_indexes_to_drop = table.find_duplicates(["id"])
    assert row_indexes_to_drop == [3]

    row_indexes_to_drop = table.find_duplicates(["a", "b"])
    assert row_indexes_to_drop == [2, 5, 8]

    table = MyPyTable(header_dups, [])
    row_indexes_to_drop = table.find_duplicates(["a"])
    assert not row_indexes_to_drop


# from PA2
def test_remove_rows_with_missing_values():
    table = MyPyTable(header_NAs, data_NAs)
    table.remove_rows_with_missing_values()
    assert len(table.data) == 3
    removed_nas = [["ID001", "A", 3.5],
            ["ID003", "C", 1.0],
            ["ID004", "D", 1.5]]
    assert table.data == removed_nas

    table = MyPyTable(header_NAs2, data_NAs2)
    table.remove_rows_with_missing_values()
    assert len(table.data) == 2
    removed_nas2 = [["ID001", 3.5, 5, 1.1],
            ["ID002", 2.2, 7, -5.3]]
    assert table.data == removed_nas2

    table = MyPyTable(header, data)
    table.remove_rows_with_missing_values()
    assert len(table.data) == 2
    assert table.data == data


# from PA2
def test_replace_missing_values_with_column_average():
    table = MyPyTable(header_NAs, data_NAs)

    table.replace_missing_values_with_column_average("b")
    assert len(table.data) == 4

    replaced_nas = [["ID001", "A", 3.5],
            ["ID002", "B", 2.0],
            ["ID003", "C", 1.0],
            ["ID004", "D", 1.5]]
    assert table.data == replaced_nas


# from PA2
def test_compute_summary_statistics():
    table = MyPyTable(header_stats, data_stats)

    stats_table = table.compute_summary_statistics(["a", "c"])
    assert stats_table.data == [['a', -2.0, 2.5, 0.25, 0.375, 0.5], ['c', 0.0, 3.0, 1.5, 1.25, 1.0]]

    data_stats_copy = data_stats.copy()
    data_stats_copy.pop(0)
    table = MyPyTable(header_stats, data_stats_copy)

    stats_table = table.compute_summary_statistics(["b"])
    assert stats_table.data == [['b', -1.0, 2.0, 0.5, 0.5, 0.5]]

    table = MyPyTable(header, [])
    stats_table = table.compute_summary_statistics(["b"])
    assert stats_table.data == []


# from PA2
def test_perform_inner_join():
    table_left = MyPyTable(header_left, data_left)
    table_right = MyPyTable(header_right, data_right)
    joined_table = table_left.perform_inner_join(table_right, ["Product"])
    assert len(joined_table.column_names) == 3
    df_left = pd.DataFrame(data_left, columns=header_left)
    df_right = pd.DataFrame(data_right, columns=header_right)
    df_joined = df_left.merge(df_right, how="inner", on=["Product"])
    check_same_lists_regardless_of_order(joined_table.data, df_joined.values.tolist())

    table_left = MyPyTable(header_car_left, data_car_left)
    table_right = MyPyTable(header_car_right, data_car_right)
    joined_table = table_left.perform_inner_join(table_right, ["CarName", "ModelYear"])
    assert len(joined_table.column_names) == 6
    df_left = pd.DataFrame(data_car_left, columns=header_car_left)
    df_right = pd.DataFrame(data_car_right, columns=header_car_right)
    df_joined = df_left.merge(df_right, how="inner", on=["CarName", "ModelYear"])
    check_same_lists_regardless_of_order(joined_table.data, df_joined.values.tolist())

    table_left = MyPyTable(header_car_left_long, data_car_left_long)
    table_right = MyPyTable(header_car_right_long, data_car_right_long)
    joined_table = table_left.perform_inner_join(table_right, ["CarName", "ModelYear"])
    assert len(joined_table.column_names) == 6
    df_left = pd.DataFrame(data_car_left_long, columns=header_car_left_long)
    df_right = pd.DataFrame(data_car_right_long, columns=header_car_right_long)
    df_joined = df_left.merge(df_right, how="inner", on=["CarName", "ModelYear"])
    check_same_lists_regardless_of_order(joined_table.data, df_joined.values.tolist())

    header_car_left_copy = copy.deepcopy(header_car_left_long)
    data_car_left_copy = copy.deepcopy(data_car_left_long)
    header_car_right_copy = copy.deepcopy(header_car_right_long)
    data_car_right_copy = copy.deepcopy(data_car_right_long)
    header_car_left_copy[0], header_car_left_copy[2] = \
        header_car_left_copy[2], header_car_left_copy[0]
    header_car_left_copy[0], header_car_left_copy[3] = \
        header_car_left_copy[3], header_car_left_copy[0]
    for row in data_car_left_copy:
        row[0], row[2] = row[2], row[0]
        row[0], row[3] = row[3], row[0]
    header_car_right_copy[1], header_car_right_copy[2] = \
        header_car_right_copy[2], header_car_right_copy[1]
    for row in data_car_right_copy:
        row[1], row[2] = row[2], row[1]
    table_left = MyPyTable(header_car_left_copy, data_car_left_copy)
    table_right = MyPyTable(header_car_right_copy, data_car_right_copy)
    joined_table = table_left.perform_inner_join(table_right, ["CarName", "ModelYear"])
    assert len(joined_table.column_names) == 6
    df_left = pd.DataFrame(data_car_left_copy, columns=header_car_left_copy)
    df_right = pd.DataFrame(data_car_right_copy, columns=header_car_right_copy)
    df_joined = df_left.merge(df_right, how="inner", on=["CarName", "ModelYear"])
    check_same_lists_regardless_of_order(joined_table.data, df_joined.values.tolist())


# from PA2
def test_perform_full_outer_join():
    table_left = MyPyTable(header_left, data_left)
    table_right = MyPyTable(header_right, data_right)
    joined_table = table_left.perform_full_outer_join(table_right, ["Product"])
    assert len(joined_table.column_names) == 3
    df_left = pd.DataFrame(data_left, columns=header_left)
    df_right = pd.DataFrame(data_right, columns=header_right)
    df_joined = df_left.merge(df_right, how="outer", on=["Product"])
    df_joined_as_list = fill_df_missing_values(df_joined)
    check_same_lists_regardless_of_order(joined_table.data, df_joined_as_list)

    table_left = MyPyTable(header_car_left, data_car_left)
    table_right = MyPyTable(header_car_right, data_car_right)
    joined_table = table_left.perform_full_outer_join(table_right, ["CarName", "ModelYear"])
    assert len(joined_table.column_names) == 6
    df_left = pd.DataFrame(data_car_left, columns=header_car_left)
    df_right = pd.DataFrame(data_car_right, columns=header_car_right)
    df_joined = df_left.merge(df_right, how="outer", on=["CarName", "ModelYear"])
    df_joined_as_list = fill_df_missing_values(df_joined)
    check_same_lists_regardless_of_order(joined_table.data, df_joined_as_list)

    table_left = MyPyTable(header_car_left_long, data_car_left_long)
    table_right = MyPyTable(header_car_right_long, data_car_right_long)
    joined_table = table_left.perform_full_outer_join(table_right, ["CarName", "ModelYear"])
    assert len(joined_table.column_names) == 6
    df_left = pd.DataFrame(data_car_left_long, columns=header_car_left_long)
    df_right = pd.DataFrame(data_car_right_long, columns=header_car_right_long)
    df_joined = df_left.merge(df_right, how="outer", on=["CarName", "ModelYear"])
    df_joined_as_list = fill_df_missing_values(df_joined)
    check_same_lists_regardless_of_order(joined_table.data, df_joined_as_list)

    table_left = MyPyTable(header_car_left_long, data_car_left_extra_long)
    table_right = MyPyTable(header_car_right_long, data_car_right_extra_long)
    joined_table = table_left.perform_full_outer_join(table_right, ["CarName", "ModelYear"])
    assert len(joined_table.column_names) == 6
    df_left = pd.DataFrame(data_car_left_extra_long, columns=header_car_left_long)
    df_right = pd.DataFrame(data_car_right_extra_long, columns=header_car_right_long)
    df_joined = df_left.merge(df_right, how="outer", on=["CarName", "ModelYear"])
    df_joined_as_list = fill_df_missing_values(df_joined)
    check_same_lists_regardless_of_order(joined_table.data, df_joined_as_list)

    header_car_left_copy = copy.deepcopy(header_car_left_long)
    data_car_left_copy = copy.deepcopy(data_car_left_long)
    header_car_right_copy = copy.deepcopy(header_car_right_long)
    data_car_right_copy = copy.deepcopy(data_car_right_long)
    header_car_left_copy[0], header_car_left_copy[2] = \
        header_car_left_copy[2], header_car_left_copy[0]
    header_car_left_copy[0], header_car_left_copy[3] = \
        header_car_left_copy[3], header_car_left_copy[0]
    for row in data_car_left_copy:
        row[0], row[2] = row[2], row[0]
        row[0], row[3] = row[3], row[0]
    header_car_right_copy[1], header_car_right_copy[2] = \
        header_car_right_copy[2], header_car_right_copy[1]
    for row in data_car_right_copy:
        row[1], row[2] = row[2], row[1]
    table_left = MyPyTable(header_car_left_copy, data_car_left_copy)
    table_right = MyPyTable(header_car_right_copy, data_car_right_copy)
    joined_table = table_left.perform_full_outer_join(table_right, ["CarName", "ModelYear"])
    assert len(joined_table.column_names) == 6
    df_left = pd.DataFrame(data_car_left_copy, columns=header_car_left_copy)
    df_right = pd.DataFrame(data_car_right_copy, columns=header_car_right_copy)
    df_joined = df_left.merge(df_right, how="outer", on=["CarName", "ModelYear"])
    df_joined_as_list = fill_df_missing_values(df_joined)
    check_same_lists_regardless_of_order(joined_table.data, df_joined_as_list)


# from PA4
def test_simple_linear_regression_classifier_fit():

    np.random.seed(0)
    X_train = [[val] for val in list(range(0, 100))]
    y_train = [row[0] * 2 + np.random.normal(0, 25) for row in X_train]

    my_lin = MySimpleLinearRegressionClassifier(
        discretizer = discretizer
    )
    my_lin.fit(X_train, y_train) 

    sk_lin_reg = LinearRegression()
    sk_lin_reg.fit(X_train, y_train)

    assert np.isclose(my_lin.regressor.slope, sk_lin_reg.coef_[0])
    assert np.isclose(my_lin.regressor.intercept, sk_lin_reg.intercept_)


# from PA4
def test_simple_linear_regression_classifier_predict():
    regressor = MySimpleLinearRegressor(slope=5, intercept=5)
    line = MySimpleLinearRegressionClassifier(
        discretizer=discretizer,
        regressor=regressor
    )

    X_test = [[0],[10],[100]]
    expected = ["low", "low", "high"]
    assert line.predict(X_test) == expected 

    regressor = MySimpleLinearRegressor(slope=1, intercept=2)
    line = MySimpleLinearRegressionClassifier(
        discretizer=discretizer,
        regressor=regressor
    )

    X_test = [[5],[10],[15]]
    expected = ["low", "low", "low"]
    assert line.predict(X_test) == expected
    
    regressor = MySimpleLinearRegressor(slope=3, intercept=20)
    line = MySimpleLinearRegressionClassifier(
        discretizer=discretizer,
        regressor=regressor
    )

    X_test = [[5],[90],[99]]
    expected = ["low", "high", "high"]
    assert line.predict(X_test) == expected


# from PA4
def test_kneighbors_classifier_kneighbors():
    X_train_class_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
    y_train_class_example1 = ["bad", "bad", "good", "good"]

    classifier = MyKNeighborsClassifier(n_neighbors=3)
    classifier.fit(X_train_class_example1, y_train_class_example1)
    X_test = [[0.33,1]]
    distances, neighbors = classifier.kneighbors(X_test)

    expected_distance = [[0.67, 1.0, 1.053043]]
    expected_neighbors = [[0,2,3]]

    print(distances)
    print(neighbors)

    assert np.allclose(distances, expected_distance)
    assert neighbors == expected_neighbors

    X_train_class_example2 = [
        [3, 2],
        [6, 6],
        [4, 1],
        [4, 4],
        [1, 2],
        [2, 0],
        [0, 3],
        [1, 6]]
    y_train_class_example2 = ["no", "yes", "no", "no", "yes", "no", "yes", "yes"]
    classifier = MyKNeighborsClassifier(n_neighbors=3)
    classifier.fit(X_train_class_example2, y_train_class_example2)
    X_test = [[2,3]] 
    distances, neighbors = classifier.kneighbors(X_test) 

    expected_distance = [[1.414214, 1.414214, 2.0]] 
    expected_neighbors = [[0, 4, 6]]

    print(distances)
    print(neighbors)

    assert np.allclose(distances, expected_distance)
    assert neighbors == expected_neighbors

    header_bramer_example = ["Attribute 1", "Attribute 2"]
    X_train_bramer_example = [
    [0.8, 6.3],
    [1.4, 8.1],
    [2.1, 7.4],
    [2.6, 14.3],
    [6.8, 12.6],
    [8.8, 9.8],
    [9.2, 11.6],
    [10.8, 9.6],
    [11.8, 9.9],
    [12.4, 6.5],
    [12.8, 1.1],
    [14.0, 19.9],
    [14.2, 18.5],
    [15.6, 17.4],
    [15.8, 12.2],
    [16.6, 6.7],
    [17.4, 4.5],
    [18.2, 6.9],
    [19.0, 3.4],
    [19.6, 11.1]]

    y_train_bramer_example = ["-", "-", "-", "+", "-", "+", "-", "+", "+", "+", "-", "-", "-",\
           "-", "-", "+", "+", "+", "-", "+"]
    classifier = MyKNeighborsClassifier(n_neighbors=5)
    classifier.fit(X_train_bramer_example, y_train_bramer_example)
    X_test = [[9.1, 11.0]]
    distances, neighbors = classifier.kneighbors(X_test) 

    expected_distance = [[0.608276, 1.236932, 2.202272, 2.801785, 2.915476]]
    expected_neighbors = [[6, 5, 7, 4, 8]]

    print(distances)
    print(neighbors)

    assert np.allclose(distances, expected_distance)
    assert neighbors == expected_neighbors


# from PA4
def test_kneighbors_classifier_predict():
    X_train_class_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
    y_train_class_example1 = ["bad", "bad", "good", "good"]

    classifier = MyKNeighborsClassifier(n_neighbors=3)
    classifier.fit(X_train_class_example1, y_train_class_example1)
    X_test = [[0.33,1]]
    predications = classifier.predict(X_test)

    expected_answer = ["good"]
    assert predications == expected_answer

    X_train_class_example2 = [
        [3, 2],
        [6, 6],
        [4, 1],
        [4, 4],
        [1, 2],
        [2, 0],
        [0, 3],
        [1, 6]]
    y_train_class_example2 = ["no", "yes", "no", "no", "yes", "no", "yes", "yes"]
    classifier = MyKNeighborsClassifier(n_neighbors=3)
    classifier.fit(X_train_class_example2, y_train_class_example2)
    X_test = [[2,3]] 
    predications = classifier.predict(X_test)
    
    expected_answer = ["yes"]
    assert predications == expected_answer

    header_bramer_example = ["Attribute 1", "Attribute 2"]
    X_train_bramer_example = [
    [0.8, 6.3],
    [1.4, 8.1],
    [2.1, 7.4],
    [2.6, 14.3],
    [6.8, 12.6],
    [8.8, 9.8],
    [9.2, 11.6],
    [10.8, 9.6],
    [11.8, 9.9],
    [12.4, 6.5],
    [12.8, 1.1],
    [14.0, 19.9],
    [14.2, 18.5],
    [15.6, 17.4],
    [15.8, 12.2],
    [16.6, 6.7],
    [17.4, 4.5],
    [18.2, 6.9],
    [19.0, 3.4],
    [19.6, 11.1]]

    y_train_bramer_example = ["-", "-", "-", "+", "-", "+", "-", "+", "+", "+", "-", "-", "-",\
           "-", "-", "+", "+", "+", "-", "+"]
    classifier = MyKNeighborsClassifier(n_neighbors=5)
    classifier.fit(X_train_bramer_example, y_train_bramer_example)
    X_test = [[9.1, 11.0]]
    predications = classifier.predict(X_test)
    
    expected_answer = ["+"]
    assert predications == expected_answer


# from PA4
def test_dummy_classifier_fit():
    np.random.seed(0)
    X_train = [[index] for index in range(100)]
    y_train = list(np.random.choice(["yes", "no"], 100, replace=True, p = [0.7, 0.3]))

    classifier = MyDummyClassifier()
    classifier.fit(X_train,y_train)

    expected_answer = "yes"
    assert classifier.most_common_label == expected_answer

    np.random.seed(0)
    X_train = [[index] for index in range(100)]
    y_train = list(np.random.choice(
    ["yes", "no", "maybe"], 100, replace=True, p=[0.2, 0.6, 0.2]))

    classifier = MyDummyClassifier()
    classifier.fit(X_train,y_train)

    expected_answer = "no"
    assert classifier.most_common_label == expected_answer

    np.random.seed(0)
    X_train = [[index] for index in range(1000)]
    y_train = list(np.random.choice(["erm", "nah", "pluh"], 1000, replace=True, p=[0.1, 0.4, 0.5])) 

    classifier = MyDummyClassifier()
    classifier.fit(X_train,y_train)

    expected_answer = "pluh"
    assert classifier.most_common_label == expected_answer


# from PA4
def test_dummy_classifier_predict():
    X_test = [[1],[2],[3]]

    np.random.seed(0)
    X_train = [[index] for index in range(100)]
    y_train = list(np.random.choice(["yes", "no"], 100, replace=True, p = [0.7, 0.3]))

    classifier = MyDummyClassifier()
    classifier.fit(X_train,y_train)
    predictions = classifier.predict(X_test)
    
    expected_answer = ["yes", "yes", "yes"]
    assert predictions == expected_answer
    
    np.random.seed(0)
    X_train = [[index] for index in range(100)]
    y_train = list(np.random.choice(
    ["yes", "no", "maybe"], 100, replace=True, p=[0.2, 0.6, 0.2]))
    
    classifier = MyDummyClassifier()
    classifier.fit(X_train,y_train)
    predictions = classifier.predict(X_test)
    
    expected_answer = ["no", "no", "no"]
    assert predictions == expected_answer
    
    np.random.seed(0)
    X_train = [[index] for index in range(1000)]
    y_train = list(np.random.choice(["erm", "nah", "pluh"], 1000, replace=True, p=[0.1, 0.4, 0.5])) 
    
    classifier = MyDummyClassifier()
    classifier.fit(X_train,y_train)
    predictions = classifier.predict(X_test)
    
    expected_answer = ["pluh", "pluh", "pluh"]
    assert predictions == expected_answer


# from PA5
def test_train_test_split():
    X_1 = [[0, 1],
       [2, 3],
       [4, 5],
       [6, 7],
       [8, 9]]
    y_1 = [0, 1, 2, 3, 4]
    X_2 = [[0, 1],
       [2, 3],
       [5, 6],
       [6, 7],
       [0, 1]]
    y_2 = [2, 3, 3, 2, 2]
    test_sizes = [0.33, 0.25, 4, 3, 2, 1]
    for X, y in zip([X_1, X_2], [y_1, y_2]):
        for test_size in test_sizes:
            X_train_solution, X_test_solution, y_train_solution, y_test_solution =\
                train_test_split(X, y, test_size=test_size, random_state=0, shuffle=False)
            X_train, X_test, y_train, y_test = myevaluation.train_test_split(X, y, test_size=test_size, random_state=0, shuffle=False)

            assert np.array_equal(X_train, X_train_solution)
            assert np.array_equal(X_test, X_test_solution)
            assert np.array_equal(y_train, y_train_solution)
            assert np.array_equal(y_test, y_test_solution)

    test_size = 2
    X_train0_notshuffled, X_test0_notshuffled, y_train0_notshuffled, y_test0_notshuffled =\
        myevaluation.train_test_split(X_1, y_1, test_size=test_size, random_state=0, shuffle=False)
    X_train0_shuffled, X_test0_shuffled, y_train0_shuffled, y_test0_shuffled =\
        myevaluation.train_test_split(X_1, y_1, test_size=test_size, random_state=0, shuffle=True)
    for i, _ in enumerate(X_train0_shuffled):
        assert y_1[X_1.index(X_train0_shuffled[i])] == y_train0_shuffled[i]
    assert not np.array_equal(X_train0_notshuffled, X_train0_shuffled)
    assert not np.array_equal(y_train0_notshuffled, y_train0_shuffled)
    assert not np.array_equal(X_test0_notshuffled, X_test0_shuffled)
    assert not np.array_equal(y_test0_notshuffled, y_test0_shuffled)
    X_train1_shuffled, X_test1_shuffled, y_train1_shuffled, y_test1_shuffled =\
        myevaluation.train_test_split(X_1, y_1, test_size=test_size, random_state=1, shuffle=True)
    assert not np.array_equal(X_train0_shuffled, X_train1_shuffled)
    assert not np.array_equal(y_train0_shuffled, y_train1_shuffled)
    assert not np.array_equal(X_test0_shuffled, X_test1_shuffled)
    assert not np.array_equal(y_test0_shuffled, y_test1_shuffled)


# from PA5
def test_kfold_split():
    X = [[0, 1], [2, 3], [4, 5], [6, 7]]
    y = [1, 2, 3, 4]

    n_splits = 2
    for tset in [X, y]:
        folds = myevaluation.kfold_split(tset, n_splits=n_splits)
        assert len(folds) > 0
        standard_kf = KFold(n_splits=n_splits)
        sklearn_folds = list(standard_kf.split(tset))
        folds_solution = []
        for fold_train_indexes, fold_test_indexes in sklearn_folds:
            folds_solution.append((list(fold_train_indexes), list(fold_test_indexes)))
        check_folds(len(tset), n_splits, folds, folds_solution)

    table = [
        [3, 2, "no"],
        [6, 6, "yes"],
        [4, 1, "no"],
        [4, 4, "no"],
        [1, 2, "yes"],
        [2, 0, "no"],
        [0, 3, "yes"],
        [1, 6, "yes"]
    ]
    for n_splits in range(2, len(table) + 1):
        folds = myevaluation.kfold_split(table, n_splits=n_splits)
        standard_kf = KFold(n_splits=n_splits)
        sklearn_folds = list(standard_kf.split(table))
        folds_solution = []
        for fold_train_indexes, fold_test_indexes in sklearn_folds:
            folds_solution.append((list(fold_train_indexes), list(fold_test_indexes)))
        check_folds(len(table), n_splits, folds, folds_solution)

    folds0_notshuffled = myevaluation.kfold_split(X, n_splits=2, random_state=0, shuffle=False)
    folds0_shuffled = myevaluation.kfold_split(X, n_splits=2, random_state=0, shuffle=True)
    for i, _ in enumerate(folds0_notshuffled):
        assert not np.array_equal(folds0_notshuffled[i], folds0_shuffled[i])
    folds1_shuffled = myevaluation.kfold_split(X, n_splits=2, random_state=1, shuffle=True)
    for i, _ in enumerate(folds0_shuffled):
        assert not np.array_equal(folds0_shuffled[i], folds1_shuffled[i])


# from PA5
def test_stratified_kfold_split():
    X = [[0, 1], [2, 3], [4, 5], [6, 4]]
    y = [0, 0, 1, 1]

    n_splits = 2
    folds = myevaluation.stratified_kfold_split(X, y, n_splits=n_splits)
    assert len(folds) > 0
    stratified_kf = StratifiedKFold(n_splits=n_splits)
    sklearn_folds = list(stratified_kf.split(X, y))
    folds_solution = []
    for fold_train_indexes, fold_test_indexes in sklearn_folds:
        folds_solution.append((list(fold_train_indexes), list(fold_test_indexes)))
    check_folds(len(y), n_splits, folds, folds_solution)
    for i in range(n_splits):
        curr_fold = folds[i]
        curr_fold_train_indexes, curr_fold_test_indexes = curr_fold
        for label in [0, 1]:
            train_yes_labels = [y[j] for j in curr_fold_train_indexes if y[j] == label]
            test_yes_labels = [y[j] for j in curr_fold_test_indexes if y[j] == label]
            min_train_label_count, min_test_label_count = get_min_label_counts(y, label, n_splits)
            assert len(train_yes_labels) >= min_train_label_count
            assert len(test_yes_labels) >= min_test_label_count

    table = [
        [3, 2],
        [6, 6],
        [4, 1],
        [4, 4],
        [1, 2],
        [2, 0],
        [0, 3],
        [1, 6]
    ]
    table_y = ["no", "yes", "no", "no", "yes", "no", "yes", "yes"]
    for n_splits in range(2, 5):
        folds = myevaluation.stratified_kfold_split(table, table_y, n_splits=n_splits)
        stratified_kf = StratifiedKFold(n_splits=n_splits)
        sklearn_folds = list(stratified_kf.split(table, table_y))
        folds_solution = []
        for fold_train_indexes, fold_test_indexes in sklearn_folds:
            folds_solution.append((list(fold_train_indexes), list(fold_test_indexes)))
        check_folds(len(table), n_splits, folds, folds_solution)

        for i in range(n_splits):
            curr_fold = folds[i]
            curr_fold_train_indexes, curr_fold_test_indexes = curr_fold
            for label in ["yes", "no"]:
                train_yes_labels = [table_y[j] for j in curr_fold_train_indexes if table_y[j] == label]
                test_yes_labels = [table_y[j] for j in curr_fold_test_indexes if table_y[j] == label]
                min_train_label_count, min_test_label_count = get_min_label_counts(table_y, label, n_splits)
                assert len(train_yes_labels) >= min_train_label_count
                assert len(test_yes_labels) >= min_test_label_count

    folds1_notshuffled = \
        myevaluation.stratified_kfold_split(X, y, n_splits=2, random_state=1, shuffle=False)
    folds1_shuffled = myevaluation.stratified_kfold_split(X, y, n_splits=2, random_state=1, shuffle=True)
    for i, _ in enumerate(folds1_notshuffled):
        assert not np.array_equal(folds1_notshuffled[i], folds1_shuffled[i])
    folds2_shuffled = myevaluation.stratified_kfold_split(X, y, n_splits=2, random_state=2, shuffle=True)
    for i, _ in enumerate(folds1_shuffled):
        assert not np.array_equal(folds1_shuffled[i], folds2_shuffled[i])


# from PA5
def test_bootstrap_sample():
    np.random.seed(0)
    size = 10000
    X = [[i, i] for i in range(size)]
    y = np.random.choice(["yes", "no", "maybe"], size=size)
    X_sample, X_out_of_bag, y_sample, y_out_of_bag = myevaluation.bootstrap_sample(X, y, random_state=1)

    X_sample = [tuple(instance) for instance in X_sample]
    X_out_of_bag = [tuple(instance) for instance in X_out_of_bag]

    percent_unique = len(set(X_sample)) / size
    assert np.isclose(percent_unique, 0.632, rtol=0.1)
    percent_unique = len(set(X_out_of_bag)) / size
    assert np.isclose(percent_unique, 0.368, rtol=0.1)

    for i, instance in enumerate(X_sample):
        orig_index = X.index(list(instance))
        assert y_sample[i] == y[orig_index]
    for i, instance in enumerate(X_out_of_bag):
        orig_index = X.index(list(instance))
        assert y_out_of_bag[i] == y[orig_index]


# from PA5
def test_confusion_matrix():
    y_true = [2, 0, 2, 2, 0, 1]
    y_pred = [0, 0, 2, 2, 0, 2]

    matrix_solution = [[2, 0, 0],
                [0, 0, 1],
                [1, 0, 2]]
    matrix = myevaluation.confusion_matrix(y_true, y_pred, [0, 1, 2])
    assert np.array_equal(matrix, matrix_solution)

    y_true = ["cat", "ant", "cat", "cat", "ant", "bird"]
    y_pred = ["ant", "ant", "cat", "cat", "ant", "cat"]
    matrix = myevaluation.confusion_matrix(y_true, y_pred, ["ant", "bird", "cat"])
    assert np.array_equal(matrix, matrix_solution)

    y_true = [0, 1, 0, 1]
    y_pred = [1, 1, 1, 0]

    matrix_solution = [[0, 2],[1, 1]]
    matrix = myevaluation.confusion_matrix(y_true, y_pred, [0, 1])
    assert np.array_equal(matrix, matrix_solution)


# from PA5
def test_accuracy_score():
    y_pred = [0, 2, 1, 3]
    y_true = [0, 1, 2, 3]

    score = myevaluation.accuracy_score(y_true, y_pred, normalize=True)
    score_sol =  accuracy_score(y_true, y_pred, normalize=True)
    assert np.isclose(score, score_sol)

    score = myevaluation.accuracy_score(y_true, y_pred, normalize=False)
    score_sol =  accuracy_score(y_true, y_pred, normalize=False)
    assert np.isclose(score, score_sol)


# from PA6
def test_binary_precision_score():
    labels = ["+", "-"]
    precision = myevaluation.binary_precision_score(pos_neg_y_true, pos_neg_perfect_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(precision, 1.0)
    precision = myevaluation.binary_precision_score(pos_neg_y_true, pos_neg_worst_possible_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(precision, 0.0)
    precision = myevaluation.binary_precision_score(pos_neg_y_true, pos_neg_ultra_liberal_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(precision, (P / (P + N)))
    precision = myevaluation.binary_precision_score(pos_neg_y_true, pos_neg_ultra_conservative_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(precision, 0.0)

    labels = ["win", "lose"]
    for label in labels:
        precision_solution = precision_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label, average="binary")
        precision = myevaluation.binary_precision_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label)
        assert np.isclose(precision, precision_solution)


# from PA6
def test_binary_recall_score():
    labels = ["+", "-"]
    recall = myevaluation.binary_recall_score(pos_neg_y_true, pos_neg_perfect_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(recall, 1.0)
    recall = myevaluation.binary_recall_score(pos_neg_y_true, pos_neg_worst_possible_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(recall, 0.0)
    recall = myevaluation.binary_recall_score(pos_neg_y_true, pos_neg_ultra_liberal_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(recall, 1.0)
    recall = myevaluation.binary_recall_score(pos_neg_y_true, pos_neg_ultra_conservative_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(recall, 0.0)

    labels = ["win", "lose"]
    for label in labels:
        recall_solution = recall_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label, average="binary")
        recall = myevaluation.binary_recall_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label)
        assert np.isclose(recall, recall_solution)


# from PA6
def test_binary_f1_score():
    labels = ["+", "-"]
    f1 = myevaluation.binary_f1_score(pos_neg_y_true, pos_neg_perfect_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(f1, 1.0)
    f1 = myevaluation.binary_f1_score(pos_neg_y_true, pos_neg_worst_possible_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(f1, 0.0)
    f1 = myevaluation.binary_f1_score(pos_neg_y_true, pos_neg_ultra_liberal_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(f1, (2 * P / (2 * P + N)))
    f1 = myevaluation.binary_f1_score(pos_neg_y_true, pos_neg_ultra_conservative_classifier_y_pred, labels=labels, pos_label="+")
    assert np.isclose(f1, 0.0)

    labels = ["win", "lose"]
    for label in labels:
        f1_solution = f1_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label, average="binary")
        f1 = myevaluation.binary_f1_score(win_lose_y_true, win_lose_y_pred, labels=labels, pos_label=label)
        assert np.isclose(f1, f1_solution)


# from PA6
def test_classification_report():
    y = ["yes", "no", "yes", "no", "yes", "no", "yes", "no"]
    y_pred = ["yes", "no", "no", "no", "yes", "yes", "yes", "no"]

    report = myevaluation.classification_report(y, y_pred, labels=["yes", "no"], pos_label="yes")

    assert report["yes"]["precision"] == 0.75
    assert report["yes"]["recall"] == 0.75
    assert report["yes"]["f1-score"] == 0.75

    assert report["no"]["precision"] == 0.75
    assert report["no"]["recall"] == 0.75
    assert report["no"]["f1-score"] == 0.75

    assert report["yes"]["support"] == 4
    assert report["no"]["support"] == 4

    assert myevaluation.accuracy_score(y, y_pred) == 0.75


# from PA6
def test_naive_bayes_classifier_fit():
    classifier = MyNaiveBayesClassifier()

    classifier.fit(X_train_inclass_example, y_train_inclass_example)

    assert classifier.priors == {"yes": 5 / 8, "no": 3 / 8}
    assert classifier.conditionals == {
        "yes": [
            {1: 4 / 5, 2: 1 / 5},
            {5: 2 / 5, 6: 3 / 5},
        ],
        "no": [
            {1: 2 / 3, 2: 1 / 3},
            {5: 2 / 3, 6: 1 / 3},
        ],
    }

    classifier.fit(X_train_iphone, y_train_iphone)

    assert classifier.priors == {"no": 5 / 15, "yes": 10 / 15}
    assert classifier.conditionals == {
        "no": [
            {1: 3 / 5, 2: 2 / 5},
            {1: 1 / 5, 2: 2 / 5, 3: 2 / 5},
            {"fair": 2 / 5, "excellent": 3 / 5},
        ],
        "yes": [
            {1: 2 / 10, 2: 8 / 10},
            {1: 3 / 10, 2: 4 / 10, 3: 3 / 10},
            {"fair": 7 / 10, "excellent": 3 / 10},
        ],
    }

    classifier.fit(X_train_train, y_train_train)

    assert classifier.priors == {
        "on time": 14 / 20,
        "late": 2 / 20,
        "very late": 3 / 20,
        "cancelled": 1 / 20,
    }
    assert classifier.conditionals == {
        "on time": [
            {"weekday": 9 / 14, "saturday": 2 / 14, "holiday": 2 / 14, "sunday": 1 / 14},
            {"spring": 4 / 14, "winter": 2 / 14, "summer": 6 / 14, "autumn": 2 / 14},
            {"none": 5 / 14, "high": 4 / 14, "normal": 5 / 14},
            {"none": 5 / 14, "slight": 8 / 14, "heavy": 1 / 14},
        ],
        "late": [
            {"weekday": 1 / 2, "saturday": 1 / 2, "holiday": 0.0, "sunday": 0.0},
            {"spring": 0.0, "winter": 1.0, "summer": 0.0, "autumn": 0.0},
            {"none": 0.0, "high": 1 / 2, "normal": 1 / 2},
            {"none": 1 / 2, "slight": 0.0, "heavy": 1 / 2},
        ],
        "very late": [
            {"weekday": 1.0, "saturday": 0.0, "holiday": 0.0, "sunday": 0.0},
            {"spring": 0.0, "winter": 2 / 3, "summer": 0.0, "autumn": 1 / 3},
            {"none": 0.0, "high": 1 / 3, "normal": 2 / 3},
            {"none": 1 / 3, "slight": 0.0, "heavy": 2 / 3},
        ],
        "cancelled": [
            {"weekday": 0.0, "saturday": 1.0, "holiday": 0.0, "sunday": 0.0},
            {"spring": 1.0, "winter": 0.0, "summer": 0.0, "autumn": 0.0},
            {"none": 0.0, "high": 1.0, "normal": 0.0},
            {"none": 0.0, "slight": 0.0, "heavy": 1.0},
        ],
    }


# from PA6
def test_naive_bayes_classifier_predict():
    classifier = MyNaiveBayesClassifier()

    classifier.fit(X_train_inclass_example, y_train_inclass_example)
    X_test_inclass = [[1, 5]]
    predictions = classifier.predict(X_test_inclass)
    assert predictions == ["yes"]

    classifier.fit(X_train_iphone, y_train_iphone)
    X_test_iphone = [
        [2, 2, "fair"],
        [1, 1, "excellent"],
    ]
    predictions = classifier.predict(X_test_iphone)
    assert predictions == ["yes", "no"]

    classifier.fit(X_train_train, y_train_train)
    X_test_train = [
        ["weekday", "winter", "high", "heavy"],
        ["weekday", "summer", "high", "heavy"],
        ["sunday", "summer", "normal", "slight"],
    ]
    predictions = classifier.predict(X_test_train)
    assert predictions == ["very late", "on time", "on time"]


# from PA7
def test_decision_tree_classifier_fit():

    tree = MyDecisionTreeClassifier()
    tree.fit(X_train_interview, y_train_interview)
    assert tree.tree == tree_interview

    tree = MyDecisionTreeClassifier()
    tree.fit(X_train_iphone, y_train_iphone)
    assert tree.tree == tree_iphone


# from PA7
def test_decision_tree_classifier_predict():

    tree = MyDecisionTreeClassifier()
    tree.fit(X_train_interview, y_train_interview)
    X_test = [
        ["Junior", "Java", "yes", "no"],
        ["Junior", "Java", "yes", "yes"]
    ]
    y_predicted = tree.predict(X_test)
    assert y_predicted == ["True", "False"]

    tree = MyDecisionTreeClassifier()
    tree.fit(X_train_iphone, y_train_iphone)
    X_test = [
        [2, 2, "fair"],
        [1, 1, "excellent"]
    ]
    y_predicted = tree.predict(X_test)
    assert y_predicted == ["yes", "yes"]


def test_project_stratified_kfold_split():
    X = [[i] for i in range(12)]
    y = [0] * 9 + [1] * 3

    folds = myevaluation.stratified_kfold_split(
        X, y, n_splits=3, random_state=42, shuffle=True
    )

    assert len(folds) == 3

    all_test_indices = []

    for train, test in folds:
        assert len(train) == 8
        assert len(test) == 4

        test_labels = [y[i] for i in test]
        assert test_labels.count(0) == 3
        assert test_labels.count(1) == 1

        assert len(set(train) & set(test)) == 0

        all_test_indices.extend(test)

    assert sorted(all_test_indices) == list(range(len(X)))

    folds_again = myevaluation.stratified_kfold_split(
        X, y, n_splits=3, random_state=42, shuffle=True
    )

    assert folds == folds_again


def test_random_attribute_subset():
    attributes = ["att0", "att1", "att2", "att3"]
    rng = np.random.default_rng(42)

    subset = myutils.random_attribute_subset(
        attributes, 2, rng
    )

    assert len(subset) == 2

    assert all(att in attributes for att in subset)

    assert len(set(subset)) == 2

    assert attributes == ["att0", "att1", "att2", "att3"]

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

    rng = np.random.default_rng(42)
    candidates = myutils.random_attribute_subset(
        attributes, 1, rng
    )

    rng = np.random.default_rng(42)

    tree = myutils.tdidt(
        instances, attributes.copy(), F=1, rng=rng
    )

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

    assert len(calls) == 3

    assert len(calls[0]) == 2

    assert len(calls[1]) == 1
    assert len(calls[2]) == 1


def test_normal_decision_tree():

    X_train = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ]

    y_train = ["no", "no", "yes", "yes"]

    clf = MyDecisionTreeClassifier()
    clf.fit(X_train, y_train)

    assert clf.tree[0] == "Attribute"

    assert clf.tree[1] == "att0"

    y_predicted = clf.predict(X_train)

    assert y_predicted == y_train


def test_random_forest_fit():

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

    clf = MyRandomForestClassifier(
        N=10, M=3, F=1, random_state=42
    )

    clf.fit(X_train, y_train)

    assert len(clf.trees) == 3

    assert len(clf.validation_scores) == 3

    for score in clf.validation_scores:
        assert 0 <= score <= 1

    assert clf.validation_scores == sorted(
        clf.validation_scores, reverse=True
    )


def test_random_forest_best_trees():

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

    clf = MyRandomForestClassifier(
        N=20, M=7, F=2, random_state=42
    )

    clf.fit(X_train, y_train)

    assert len(clf.all_validation_scores) == 20

    assert len(clf.trees) == 7

    expected_scores = sorted(
        clf.all_validation_scores, reverse=True
    )[:7]

    assert clf.validation_scores == expected_scores


def test_random_forest_predict():

    clf = MyRandomForestClassifier(N=3, M=3, F=1)

    clf.header = ["att0"]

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

    X_test = [[0], [1]]

    expected = [0, 1]

    assert clf.predict(X_test) == expected


def test_random_forest_complete():

    X_train = [
        [0, 0], [0, 1], [0, 2], [0, 3],
        [1, 0], [1, 1], [1, 2], [1, 3]
    ] * 5

    y_train = [0, 0, 0, 0, 1, 1, 1, 1] * 5

    clf = MyRandomForestClassifier(
        N=20, M=7, F=2, random_state=42
    )

    clf.fit(X_train, y_train)

    X_test = [[0, 1], [1, 2], [0, 3], [1, 0]]
    expected = [0, 1, 0, 1]

    y_predicted = clf.predict(X_test)

    assert y_predicted == expected

    clf.fit(X_train, y_train)

    assert len(clf.trees) == 7

    assert clf.predict(X_test) == expected


def test_random_forest_tie():

    clf = MyRandomForestClassifier(N=2, M=2, F=1)
    clf.header = ["att0"]

    clf.trees = [
        ["Leaf", 1, 2, 2],
        ["Leaf", 0, 2, 2]
    ]

    assert clf.predict([[0]]) == [0]

def test_macro_metrics():
    y_true = [0, 0, 0, 1]
    y_pred = [0, 0, 0, 0]

    precision, recall, f1 = myevaluation.macro_metrics(
        y_true, y_pred, labels=[0, 1]
    )

    assert np.isclose(precision, 0.375)
    assert np.isclose(recall, 0.5)
    assert np.isclose(f1, 3 / 7)