# Machine Learning Lab — Semester 5

Name: Rishabh R
Roll number: CSE24143
Class & Section: CSE 'B'

Lab work for the **Machine Learning** course in Semester 5 of B.Tech CSE.
The labs start with Python and NumPy basics, then write kNN, decision trees and perceptrons by hand and compare them with scikit-learn, ensembles, PCA and model explanations.

## Labs

| Lab | Topic | What it does |
|---|---|---|
| [01](Lab-01-python-basics) | Python basics | pairs that add up to a target, most frequent character, matrix power, range of a list, mean / median / mode |
| [02](Lab-02-data-exploration) | Data exploration | product costs from purchase data with a pseudo-inverse, IRCTC stock price statistics, exploring the thyroid dataset |
| [03](Lab-03-encoding-distances-kmeans) | Encoding, distances, k-means | label and one-hot encoding, Minkowski distance, dot product, norm, mean, variance and k-means, each written by hand and checked against NumPy / SciPy |
| [04](Lab-04-encoding-minkowski-distance) | Encoding and Minkowski distance | label and one-hot encoding with pandas; own Minkowski distance vs SciPy for p = 1 to 10 |
| [05](Lab-05-knn-from-scratch) | kNN from scratch | k-nearest neighbours with own distance metrics, own sorting (bubble, insertion, merge) and majority or weighted voting |
| [06](Lab-06-knn-own-vs-genai-vs-sklearn) | kNN: own vs GenAI vs scikit-learn | the Lab 05 kNN against a GenAI-written version and scikit-learn, on accuracy, precision, recall and F1 |
| [07](Lab-07-decision-tree-from-scratch) | Decision tree from scratch | entropy, Gini, information gain and binning, an own tree classifier vs scikit-learn, tree and decision-boundary plots |
| [08](Lab-08-perceptron-activation-functions) | Perceptron | a perceptron learning the AND gate with step, bipolar step, sigmoid, tanh, ReLU and leaky ReLU; why one perceptron cannot learn XOR; a back-propagation network; scikit-learn's MLP |
| [09](Lab-09-classifier-comparison-tuning-lime) | Comparing classifiers | perceptron, SVM, decision tree, random forest, AdaBoost, XGBoost, CatBoost, naive Bayes and MLP with randomized hyper-parameter search, explained with LIME |
| [10](Lab-10-pca-and-stacking-ensembles) | PCA and stacking | base models vs a stacking ensemble, feature correlations, and PCA keeping 99 % of the variance |

## How to run

Python 3.10+ with:

```
pip install numpy pandas matplotlib seaborn scipy scikit-learn openpyxl xgboost catboost lime
```

Run a lab from its own folder:

```
cd Lab-01-python-basics
python matrix_power.py
```

Output:

```
Matrix A: [[2, 3], [1, 4]]
A^3:
[32, 93]
[31, 94]
```

## Datasets

The datasets are not included in this repository. Put the file a lab needs into that lab's folder before running it:

| Labs | File |
|---|---|
| 02 | `Lab Session Data.xlsx` (IRCTC sheet) and `thyroid_dataset.xlsx` |
| 03 | `marketing_campaign.xlsx` |
| 04 | `Lab Session Data.xlsx` (marketing_campaign sheet) |
| 05 | `project_dataset.csv` (Lab 06 creates it from the Uniswap file) |
| 06 to 10 | `uniswap_v3_swaps_synthetic.csv` |
