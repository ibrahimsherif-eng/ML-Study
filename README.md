# Machine Learning Study Notes

These notes and Python notebooks follow my study of machine learning using [Stanford CS229](https://cs229.stanford.edu/) as a primary reference. Each lesson connects a mathematical idea to an experiment. For a complete example, start with [the handwritten network](#backpropagation-case-study).

[Reading path](#reading-path) · [Run an experiment](#run-an-experiment) · [Backpropagation case study](#backpropagation-case-study) · [Next steps](#next-steps)

## Reading path

| Lessons | Focus | A question to investigate |
| --- | --- | --- |
| [01](Lec_01_Linear%20Regression)–[02](Lec_02_Logistic%20Regression) | Linear and logistic regression | How does the learning rate change convergence? |
| 03–06 | Perceptron, GLMs, GDA, Naive Bayes, SVMs and kernels | What does each classifier assume about the data? |
| 07–09 | Neural networks, [backpropagation](Lec_08_Backpropagation%20%26%20Vectorization) and regularization | How do matrix shapes change during the backward pass? |
| 10–12 | Clustering, PCA and [ICA](Lec_12_ICA) | What makes components independent or uncorrelated? |

## Run an experiment

```bash
python -m pip install jupyterlab numpy pandas scipy matplotlib seaborn scikit-learn
python -m jupyter lab
```

Open a lesson's `Notes.md` and `Notebook.ipynb` side by side. In a working copy, point `pd.read_csv` to the lesson's `Dataset.csv` before running the cells in order. Several notebooks reference machine-specific paths or earlier filenames. Run Jupyter from the lesson directory if you use a relative path such as `pd.read_csv("Dataset.csv")`. Lesson 10 has two similarly named folders, so pick the one containing the notebook.

For a first exercise, find `batch_gradient_descent` in lesson 01, change one parameter at a time and compare the loss curves. In lesson 08, follow `forward`, `compute_loss` and `backward` through one update.

## Backpropagation case study

[Lesson 08](Lec_08_Backpropagation%20%26%20Vectorization/Notebook.ipynb) asks whether a small neural network can separate customers who stayed from those who left. It is also a way to check whether the derivative and matrix dimensions in a handwritten implementation make sense.

```mermaid
flowchart LR
    A[13 input features] --> B[8 ReLU units]
    B --> C[One sigmoid output]
    C --> D[Logistic loss]
    D --> E[Backward pass]
    E --> F[Mini-batch update]
    F --> B
```

*The first weight matrix has shape 13 × 8. The second maps eight hidden activations to a single output. Both are updated during training.*

The notebook drops the row number, customer identifier and surname before modeling. A stratified split produces 8,000 training examples and 2,000 test examples. The training loop uses a learning rate of 0.5, batches of 64 and 2,000 iterations. Use the NumPy routines in `forward`, `backward` and `train` to follow one update.

![Average logistic loss decreasing sharply in the first few hundred iterations and then leveling out](docs/assets/loss.png)

*Training loss ends at 0.3448 in the saved run. The corresponding test loss is 0.3495.*

| Threshold decisions | Ranking across thresholds |
| --- | --- |
| ![Confusion matrix with 1534 true negatives, 59 false positives, 230 false negatives and 177 true positives](docs/assets/matrix.png) | ![ROC curve for the handwritten MLP with area 0.851](docs/assets/roc.png) |
| Of 407 exits, the classifier caught 177 and missed 230. | ROC-AUC measures ranking over thresholds. It does not determine which threshold to use. |

### What the saved results show

| Implementation | Test accuracy | ROC-AUC |
| --- | ---: | ---: |
| NumPy backpropagation | 85.55% | 0.8512 |
| scikit-learn MLP reference | 83.10% | 0.7910 |

The NumPy network flagged 236 examples as exits. Of these, 177 were correct, giving 75% precision. Of the 407 actual exits it detected only 177, giving 43.49% recall. That trade-off matters if missing a customer likely to leave is costly. The implementations use different training procedures, so this one run cannot establish that one framework is generally better.

### Exercises to try

- Trace the output error through both matrix multiplications and check each gradient against the corresponding weight shape.
- Repeat the batch-size experiment with the same initialization and compare the number of gradient updates with the number of passes over the data.
- Choose a probability threshold on a separate validation split, then report false alarms and missed exits on untouched data.

All three figures above are original saved notebook outputs. No customer rows are reproduced.

## Next steps

Make the data paths portable, consolidate the lesson 10 notes and record tested package versions. Course materials retain their original authorship.

Study notes and implementations by Ibrahim Sherif.
