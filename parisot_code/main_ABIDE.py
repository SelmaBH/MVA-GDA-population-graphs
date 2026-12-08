# Copyright (C) 2017 Sarah Parisot <s.parisot@imperial.ac.uk>, Sofia Ira Ktena <ira.ktena@imperial.ac.uk>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
import time
import argparse
import os

import numpy as np
from scipy import sparse
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedShuffleSplit
)
from scipy.spatial import distance
from sklearn.linear_model import RidgeClassifier
import sklearn.metrics

import pandas as pd

import ABIDEParser as Reader
import train_GCN as Train


def train_fold(train_ind, test_ind, val_ind, graph_feat,
               features, y, y_data, params, subject_IDs):

    print(len(train_ind))

    # Feature selection
    labeled_ind = Reader.site_percentage(
        train_ind,
        params['num_training'],
        subject_IDs
    )

    x_data = Reader.feature_selection(
        features,
        y,
        labeled_ind,
        params['num_features']
    )

    fold_size = len(test_ind)

    # Connectivity graph
    distv = distance.pdist(
        x_data,
        metric='correlation'
    )

    dist = distance.squareform(distv)

    sigma = np.mean(dist)

    sparse_graph = np.exp(
        -dist ** 2 / (2 * sigma ** 2)
    )

    # Proposed graph
    final_graph = graph_feat * sparse_graph



    # Random graph with same density


    n_nodes = final_graph.shape[0]

    n_edges = np.count_nonzero(final_graph) // 2

    random_graph = np.zeros((n_nodes, n_nodes))

    possible_edges = [(i, j) for i in range(n_nodes)
                  for j in range(i + 1, n_nodes)]

    selected = np.random.choice(len(possible_edges), n_edges, replace=False)
    for k in selected:
        i, j = possible_edges[k]
        random_graph[i, j] = 1
        random_graph[j, i] = 1

    if params['save'] == 1:
        graph_dir = 'results/graphs'
        os.makedirs(graph_dir, exist_ok=True)
        np.save(
        f'{graph_dir}/{params["graph_name"]}_fold_{params["fold"]}_proposed.npy',
        final_graph
    )
        np.save(
        f'{graph_dir}/{params["graph_name"]}_fold_{params["fold"]}_random.npy',
        random_graph
    )
        print(f"Graphs saved: {params['graph_name']} - Fold {params['fold']}")
   
   
   
    # Linear classifier


    clf = RidgeClassifier()

    clf.fit(
        x_data[train_ind, :],
        y[train_ind].ravel()
    )

    lin_acc = clf.score(
        x_data[test_ind, :],
        y[test_ind].ravel()
    )

    pred = clf.decision_function(
        x_data[test_ind, :]
    )

    lin_auc = sklearn.metrics.roc_auc_score(
        y[test_ind].ravel() - 1,
        pred
    )

    print("Ridge Accuracy:", lin_acc)
    print("Ridge AUC:", lin_auc)



    graph_features = sparse.coo_matrix(
        x_data
    ).tolil()


    # Proposed GCN


    test_acc, test_auc = Train.run_training(
        final_graph,
        graph_features,
        y_data,
        train_ind,
        val_ind,
        test_ind,
        params
    )

    print("Proposed GCN:", test_acc, test_auc)


    # Random GCN

    random_acc, random_auc = Train.run_training(
        random_graph,
        graph_features,
        y_data,
        train_ind,
        val_ind,
        test_ind,
        params
    )

    print("Random GCN:", random_acc, random_auc)


    return (
        test_acc,
        test_auc,
        random_acc,
        random_auc,
        lin_acc,
        lin_auc,
        fold_size
    )
def main():

    parser = argparse.ArgumentParser(
        description='Graph CNNs for ABIDE classification'
    )

    parser.add_argument('--dropout', default=0.3, type=float)
    parser.add_argument('--decay', default=5e-4, type=float)
    parser.add_argument('--hidden', default=16, type=int)
    parser.add_argument('--lrate', default=0.005, type=float)
    parser.add_argument('--atlas', default='ho')
    parser.add_argument('--epochs', default=150, type=int)
    parser.add_argument('--num_features', default=2000, type=int)
    parser.add_argument('--num_training', default=1.0, type=float)
    parser.add_argument('--depth', default=0, type=int)
    parser.add_argument('--model', default='gcn_cheby')
    parser.add_argument('--seed', default=123, type=int)
    parser.add_argument('--folds', default=11, type=int)
    parser.add_argument('--save', default=1, type=int)
    parser.add_argument('--connectivity', default='correlation')

    args = parser.parse_args()

    # GCN parameters
    params = dict()

    params['model'] = args.model
    params['lrate'] = args.lrate
    params['epochs'] = args.epochs
    params['dropout'] = args.dropout
    params['hidden'] = args.hidden
    params['decay'] = args.decay
    params['early_stopping'] = args.epochs
    params['max_degree'] = 3
    params['depth'] = args.depth
    params['seed'] = args.seed

    params['num_features'] = args.num_features
    params['num_training'] = args.num_training

    atlas = args.atlas
    connectivity = args.connectivity

    # Load ABIDE data

    subject_IDs = Reader.get_ids()

    labels = Reader.get_subject_score(
        subject_IDs,
        score='DX_GROUP'
    )

    num_classes = 2
    num_nodes = len(subject_IDs)

    y_data = np.zeros([num_nodes, num_classes])
    y = np.zeros([num_nodes, 1])

    for i in range(num_nodes):

        y_data[i, int(labels[subject_IDs[i]]) - 1] = 1

        y[i] = int(labels[subject_IDs[i]])

    # Connectivity features
    features = Reader.get_networks(
        subject_IDs,
        kind=connectivity,
        atlas_name=atlas
    )


    # Phenotypic graphs


    graph_sex = Reader.create_affinity_graph_from_scores(
        ['SEX'], subject_IDs
    )

    graph_site = Reader.create_affinity_graph_from_scores(
        ['SITE_ID'], subject_IDs
    )

    graph_age = Reader.create_affinity_graph_from_scores(
        ['AGE_AT_SCAN'], subject_IDs
    )

    graph_sex_site = Reader.create_affinity_graph_from_scores(
        ['SEX', 'SITE_ID'], subject_IDs
    )

    graph_sex_age = Reader.create_affinity_graph_from_scores(
        ['SEX', 'AGE_AT_SCAN'], subject_IDs
    )

    graph_site_age = Reader.create_affinity_graph_from_scores(
        ['SITE_ID', 'AGE_AT_SCAN'], subject_IDs
    )

    graph_sex_site_age = Reader.create_affinity_graph_from_scores(
        ['SEX', 'SITE_ID', 'AGE_AT_SCAN'], subject_IDs
    )

    # Cross validation


    skf = StratifiedKFold(
        n_splits=10
    )

    cv_splits = list(
        skf.split(features, np.squeeze(y))
    )

    if args.folds == 11:
        selected_folds = list(enumerate(cv_splits))
    else:
        selected_folds = [
            (args.folds, cv_splits[args.folds])
        ]

    # Graphs


    graphs = {
        'SEX': graph_sex,
        'SITE': graph_site,
        'AGE': graph_age,
        'SEX_SITE': graph_sex_site,
        'SEX_AGE': graph_sex_age,
        'SITE_AGE': graph_site_age,
        'SEX_SITE_AGE': graph_sex_site_age
    }

    all_results = {}

    for graph_name, graph in graphs.items():

        print("\nResults using graph:", graph_name)

        scores = []

        for fold_number, (train_ind, test_ind) in selected_folds:

            # Validation split
            split = StratifiedShuffleSplit(
                n_splits=1,
                test_size=0.10,
                random_state=123 + fold_number
            )

            train_local, val_local = next(
                split.split(
                    features[train_ind],
                    np.squeeze(y[train_ind])
                )
            )

            train_final = train_ind[train_local]
            val_ind = train_ind[val_local]
            params['save'] = args.save
            params['graph_name'] = graph_name
            params['fold'] = fold_number + 1
            result = train_fold(
                train_final,
                test_ind,
                val_ind,
                graph,
                features,
                y,
                y_data,
                params,
                subject_IDs
            )

            scores.append(result)
            all_results[graph_name] = scores
            if args.save == 1:
                os.makedirs('results/excel', exist_ok=True)
                df_scores = pd.DataFrame(scores,
        columns=[
            'Proposed_Accuracy',
            'Proposed_AUC',
            'Random_Accuracy',
            'Random_AUC',
            'Ridge_Accuracy',
            'Ridge_AUC',
            'Test_Size'
        ]
    )
                df_scores.insert(
        0, 'Fold',
        [i + 1 for i in range(len(scores))]
    )
                df_scores.to_excel(
        f'results/excel/ABIDE_{graph_name}.xlsx',
        index=False
    )
            print(f"Graph: {graph_name}, Fold: {fold_number + 1} saved!")



    summary = []

    for graph_name, scores in all_results.items():

        scores = np.array(scores)

        row = {
            'Graph': graph_name,

            'Proposed_Accuracy':
                np.mean(scores[:, 0]) * 100,

            'Proposed_AUC':
                np.mean(scores[:, 1]),

            'Random_Accuracy':
                np.mean(scores[:, 2]) * 100,

            'Random_AUC':
                np.mean(scores[:, 3]),

            'Ridge_Accuracy':
                np.mean(scores[:, 4]) * 100,

            'Ridge_AUC':
                np.mean(scores[:, 5])
        }

        summary.append(row)

    df = pd.DataFrame(summary)

    print("\nFINAL RESULTS")

    print(df.round(4).to_string(index=False))


    # Save results


    if args.save == 1:

        os.makedirs('results', exist_ok=True)

        df.to_csv(
            'results/ABIDE_summary.csv',
            index=False
        )

        print("\nResults saved successfully!")


if __name__ == "__main__":
    main()