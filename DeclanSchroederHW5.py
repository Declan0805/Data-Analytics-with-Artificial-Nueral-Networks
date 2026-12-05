from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay,precision_score, recall_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
import numpy as np
import matplotlib.pyplot as plt

def perceptron(X, y, test_size, title):
    print(f"\nTitle: {title}")
    print(f"Testing percentage: {test_size * 100:.0f}")
    print(f"Number of features: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=0)
    # Standardizing the features
    sc = StandardScaler()
    # Fitting and transforming the training data
    X_train_std = sc.fit_transform(X_train)
    X_test_std = sc.transform(X_test)

    # The Perceptron model params
    ppn = Perceptron(max_iter=1000, eta0=1.0, random_state=0)
    print(ppn)
    # PPN fitting
    ppn.fit(X_train_std, y_train)

    y_pred = ppn.predict(X_test_std)

    print(f"Test sample labels \n{y_test}")
    print(f"Test samples classified as: \n{y_pred}")

    # Accuracy information
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.2f}")
    if len(np.unique(y)) == 2:
        positive_label = np.max(y)

        precision = precision_score(y_test, y_pred, pos_label=positive_label)
        recall = recall_score(y_test, y_pred, pos_label=positive_label)
        f1 = f1_score(y_test, y_pred, pos_label=positive_label)

        y_score = ppn.decision_function(X_test_std)
        roc_auc = roc_auc_score(y_test, y_score)



        print(f"Precision {precision:.2f}")
        print(f"Recall {recall:.2f}")
        print(f"F1 {f1:.2f}")
        print(f"ROC AUC {roc_auc:.2f}")
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion Matrix:\n{cm}")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=ppn.classes_)
    # Plotting the confusion matrix
    disp.plot()
    plt.title(title)
    plt.savefig(f'{title}.png')
    plt.close()

def mlp(X, y, test_size, hidden_layer_sizes, max_iter, alpha, activation, title):
    # Splitting the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=0)
    # Standardizing the features
    sc = StandardScaler()
    X_train_std = sc.fit_transform(X_train)
    X_test_std = sc.transform(X_test)
    mlp = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes, max_iter=max_iter, alpha=alpha, activation=activation, random_state=0)
    mlp.fit(X_train_std, y_train)
    y_pred = mlp.predict(X_test_std)
    accuracy = accuracy_score(y_test, y_pred)

    # Table info
    print(f"Title-{title}")
    print(f"Number of hidden layers: {len(hidden_layer_sizes)}")
    print(f"Neurons per layer: {hidden_layer_sizes}")
    print(f"Maximum iterations: {max_iter}")
    print(f"Actual Iterations: {mlp.n_iter_}")
    print(f"Alpha: {alpha}")
    print(f"Activation: {activation}")
    print(f"Accuracy: {accuracy:.2f}")
    # Plotting the mlp confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=mlp.classes_)
    disp.plot()
    plt.title(title)
    plt.savefig(f'{title}.png')
    plt.close()

def main():
    # Iris dataset and experiments below
    iris = datasets.load_iris()
    # Perceptron experiment runs
    perceptron(iris.data, iris.target, 0.2, "Three Class Classification")
    perceptron(iris.data[0:100], iris.target[0:100], 0.2, "Run 1-Classes 1-2 Classification")
    perceptron(iris.data[50:150], iris.target[50:150], 0.2, "Run 2-Classes 2-3 Classification")
    perceptron(iris.data[0:100], iris.target[0:100], 0.3, "Run 3-Classes 1-2")
    perceptron(iris.data[50:150], iris.target[50:150], 0.3, "Run 4-Classes 2-3")
    perceptron(iris.data[0:100, 0:2], iris.target[0:100], 0.2, "Run 5-Classes 1-2")
    perceptron(iris.data[50:150, 0:2], iris.target[50:150], 0.2, "Run 6-Classes 2-3")
    perceptron(iris.data[0:100, 2:4], iris.target[0:100], 0.2, "Run 7-Classes 1-2")
    perceptron(iris.data[50:150, 2:4], iris.target[50:150], 0.2, "Run 8-Classes 2-3")

    # Digits dataset and experiments below
    digits = datasets.load_digits()

    # Digits Experiments
    # Different max iterations
    mlp(digits.data, digits.target, 0.2, (20, 20), 500, 0.0001, "relu", "MLP Run 1")
    mlp(digits.data, digits.target, 0.2, (20, 20), 50, 0.0001, "relu", "MLP Run 2")
    mlp(digits.data, digits.target, 0.2, (20, 20), 100, 0.0001, "relu", "MLP Run 3")
    mlp(digits.data, digits.target, 0.2, (20, 20), 200, 0.0001, "relu", "MLP Run 4")
    # Different num of hidden layers
    mlp(digits.data, digits.target, 0.2, (20,), 510, 0.0001, "relu", "MLP Run 5")
    mlp(digits.data, digits.target, 0.2, (20, 20, 20), 520, 0.0001, "relu", "MLP Run 6")
    mlp(digits.data, digits.target, 0.2, (20, 20, 20, 20), 530, 0.0001, "relu", "MLP Run 7")
    # Different numbers of neurons
    mlp(digits.data, digits.target, 0.2, (10, 10), 540, 0.0001, "relu", "MLP Run 8")
    mlp(digits.data, digits.target, 0.2, (40, 40), 550, 0.0001, "relu", "MLP Run 9")
    mlp(digits.data, digits.target, 0.2, (100, 100), 560, 0.0001, "relu", "MLP Run 10")
    mlp(digits.data, digits.target, 0.2, (100, 40, 100), 570, 0.0001, "relu", "MLP Run 11")
    # Different activations
    mlp(digits.data, digits.target, 0.2, (20, 20), 580, 0.0001, "tanh", "MLP Run 12")
    mlp(digits.data, digits.target, 0.2, (20, 20), 590, 0.0001, "identity", "MLP Run 13")
    mlp(digits.data, digits.target, 0.2, (20, 20), 600, 0.0001, "logistic", "MLP Run 14")

    # Different alpha values
    mlp(digits.data, digits.target, 0.2, (20, 20), 610, 0.01, "relu", "MLP Run 15")

if __name__ == "__main__":
    main()