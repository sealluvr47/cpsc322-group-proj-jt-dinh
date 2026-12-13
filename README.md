# Diabetes Classification Using Machine Learning

**Authors:** Dinh Dinh Le and Jason Truong  
**Course:** CPSC 322 – Data Science Algorithms  
**Semester:** Fall 2026

## Project Description

This project uses machine learning to predict whether a person has reported prediabetes or diabetes based on health and lifestyle information.

We use three classification algorithms:

- Decision Tree
- Random Forest
- Naive Bayes

We compare their performance using different groups of attributes to determine whether adding more health information improves classification results.

## Dataset

We use the Diabetes Health Indicators Dataset from the 2015 Behavioral Risk Factor Surveillance System (BRFSS).

The dataset contains 253,680 instances, 21 predictor attributes, and one class label.

The class labels are:

- 0: No reported diabetes
- 1: Reported prediabetes or diabetes

Dataset source: [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)

## Classification Experiments

We use three groups of attributes:

| Experiment | Attributes |
|---|---|
| A | Age, Sex, BMI |
| B | Age, Sex, BMI, HighBP, HighChol |
| C | Age, Sex, BMI, HighBP, HighChol, GenHlth, PhysActivity, Smoker |

We use stratified splitting to preserve the original class distribution with two-thirds of the dataset used as the remainder set and one-third used as the test set.

We evaluate the classifiers using accuracy, precision, recall, F1 score, and confusion matrices. We also test different values of N, M, and F for Random Forest.

## Project Organization

- `analysis.ipynb`: Technical report containing data preparation, visualizations, classification experiments, results, and conclusions.
- `input_data/`: Contains the original dataset.
- `output_data/`: Contains classification results, Random Forest parameter tuning results, and confusion matrices.
- `mysklearn/myclassifiers.py`: Classification algorithms.
- `mysklearn/myevaluation.py`: Data splitting and evaluation methods.
- `mysklearn/myutils.py`: Helper functions for data analysis and classification.
- `mysklearn/mypytable.py`: Data loading and table operations.
- `test_myrandomforest.py`: Unit tests for Random Forest.
- `test_stratified_kfold.py`: Unit tests for stratified splitting.
- `project_plan.ipynb`: Initial project proposal.
- `README.md`: Project description and instructions.

## Required Libraries

- NumPy
- Pandas
- Matplotlib
- Tabulate
- Pytest
- Jupyter Notebook

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/sealluvr47/cpsc322-group-proj-jt-dinh.git
cd cpsc322-group-proj-jt-dinh
```

### 2. Install the required libraries

```bash
python -m pip install numpy pandas matplotlib tabulate pytest notebook
```

### 3. Run the unit tests

```bash
python -m pytest
```

### 4. Open the Jupyter Notebook

```bash
jupyter notebook analysis.ipynb
```

Run all cells in order to reproduce the data analysis, visualizations, classification experiments, and evaluation results.

The Random Forest experiments may take longer to complete because multiple decision trees are generated for different parameter settings.

