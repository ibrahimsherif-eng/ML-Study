# Machine Learning Study Notes

![Python](https://img.shields.io/badge/Python-NumPy%20%2B%20SciPy-306998) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-B54708)

My working notes and Python experiments while studying machine learning with [Stanford CS229](https://cs229.stanford.edu/) as a primary reference. I use small datasets to connect equations to code, from a gradient update to a complete training loop.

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

Open a lesson's `Notes.md` and `Notebook.ipynb` side by side. In a working copy, point `pd.read_csv` to the lesson's `Dataset.csv` before running the cells in order. Several notebooks reference machine-specific paths or earlier filenames. Lesson 10 has two similarly named folders, so pick the one containing the notebook.

For a first exercise, find `batch_gradient_descent` in lesson 01, change one parameter at a time and compare the loss curves. In lesson 08, follow `forward`, `compute_loss` and `backward` through one update.

## Next steps

Make the data paths portable, consolidate the lesson 10 notes and record tested package versions. Course materials retain their original authorship.

Study notes and implementations by Ibrahim Sherif.
