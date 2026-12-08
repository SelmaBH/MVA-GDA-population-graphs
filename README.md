# Population graphs for autism prediction: a critical study

Group project for the Geometric Data Analysis course (MVA, ENS Paris-Saclay), by Sarah Benmessai, Nathalie Heinzelmeier and Selma Belmehel.

We study *Spectral Graph Convolutions for Population-based Disease Prediction* (Parisot et al., 2017), which classifies autism on ABIDE (871 subjects) with a ChebGCN on a population graph, and ask whether the graph really helps.

## Contents

```
parisot_code/       the authors' code, adapted to save the graphs and results
    main_ABIDE.py       runs the ChebGCN for one population graph (sex, site, age, ...)
    visualize_graph.py  plots the saved graphs
    results/excel/      accuracy and AUC per fold, for each graph
    results/graphs/     the population graphs and random graphs of each fold (.npy)
    visualisations/     the plotted graphs
notebooks/
    01_data.ipynb                   connectivity features and the same folds as the authors' code
    02_graph_analysis.ipynb         density, homophily and site structure of the graphs
    03_models_without_graph.ipynb   ridge, logistic regression and linear SVM, compared with ChebGCN
    04_chebgcn_no_edges.ipynb       the same ChebGCN on a graph with no edges
    05_toy_example.ipynb            how a Chebyshev convolution moves information on a small graph
```
## Main results

All results use the same 10 folds as the authors' code.

| Model | Accuracy |
|---|---|
| ChebGCN, sex + site graph (authors' code) | 67.2% |
| ChebGCN, random graph (authors' code) | 65.7% |
| ChebGCN, no edges | 67.6% |
| Ridge classifier | 66.5% |
| Ridge classifier, site-centred features | 68.0% |
| Logistic regression | 67.0% |
| Linear SVM | 66.8% |

None of the differences with the ChebGCN on the sex + site graph is significant. The population graph is very dense and its homophily is at chance level, so it does not bring any information about the diagnosis.
