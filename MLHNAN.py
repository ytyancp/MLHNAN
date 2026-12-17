"""MLHNAN: A Hybrid Sampling Method for Multi-Label Imbalanced Data Classification."""

import math
import random
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def Imbalance(X,y):
    """Return per-label imbalance ratios, their mean, and positive counts."""
    countmatrix=[]
    for i in range(y.shape[1]):
        count0=0
        count1=0
        for j in range(y.shape[0]):
            if y[j,i]==1:
                count1+=1
            else:
                count0+=1
        countmatrix.append(count1)
    maxcount=max(countmatrix)
    ImbalanceRatioMatrix=[maxcount/i for i in countmatrix]
    MaxIR=max(ImbalanceRatioMatrix)
    MeanIR=sum(ImbalanceRatioMatrix)/len(ImbalanceRatioMatrix)
    return ImbalanceRatioMatrix,MeanIR,countmatrix


def Labeltype(X,y,label_names):
    """Split labels by their imbalance relative to the mean."""
    ImbalanceRatioMatrix,MeanIR,_=Imbalance(X,y)
    DifferenceImbalanceRatioMatrix=[i-MeanIR for i in ImbalanceRatioMatrix]
    MinLabelIndex=[]
    MajLabelIndex=[]
    count=0
    for i in (DifferenceImbalanceRatioMatrix):
        if i>0:
            MinLabelIndex.append(count)
        else:
            MajLabelIndex.append(count)
        count+=1
    MinLabelName=[]
    MajLabelName=[]
    for i in MinLabelIndex:
        MinLabelName.append(label_names[i][0])
    for i in MajLabelIndex:
        MajLabelName.append(label_names[i][0])
    MinLabeldic=dict(zip(MinLabelIndex,MinLabelName))
    MajLabeldic=dict(zip(MajLabelIndex,MajLabelName))
    return MinLabeldic,MajLabeldic


def ImR(X,y):
    """Return the larger class count divided by the smaller for each label."""
    Imr=[]
    for i in range(y.shape[1]):
        count0=0
        count1=0
        for j in range(y.shape[0]):
            if y[j,i]==1:
                count1+=1
            else:
                count0+=1
        if count1<=count0:
            Imr.append(count0/count1)
        else:
            Imr.append(count1/count0)
    return Imr


def SearchENaN(dfX):
    """Return extended natural neighbors for each instance."""
    TH = dfX.shape[0] + 1
    ENAN = []

    for k in range(1, dfX.shape[0]):
        RKNN = []
        stopcount = 0
        nbs = NearestNeighbors(n_neighbors=k + 1, metric='euclidean', algorithm='kd_tree').fit(dfX)
        _, indices = nbs.kneighbors(dfX)

        for i in range(dfX.shape[0]):
            tem = [j for j in range(dfX.shape[0]) if i in indices[j, 1:]]
            RKNN.append(tem)

        stopcount = sum(1 for q in RKNN if not q)
        if TH == stopcount:
            break
        else:
            TH = stopcount

    for i in range(dfX.shape[0]):
        ENANi = list(set(indices[i, 1:]) | set(RKNN[i]))
        ENAN.append(ENANi)

    return ENAN


def SearchNaN(dfX):
    """Return mutual natural neighbors and nearest-neighbor indices."""
    TH=dfX.shape[0]+1
    NaN=[]
    for k in range(1,dfX.shape[0]):
        RKNN=[]
        stopcount=0
        nbs=NearestNeighbors(n_neighbors=k+1,metric='euclidean',algorithm='kd_tree').fit(dfX)
        euclidean,indices= nbs.kneighbors(dfX)
        for i in range(dfX.shape[0]):
            tem=[j for j in range(dfX.shape[0]) if i in indices[j,1:]]
            RKNN.append(tem)
        for q in RKNN:
            if q == []:
                stopcount=stopcount+1
        if TH==stopcount:
            break
        else:
            TH=stopcount
    for i in range(dfX.shape[0]):
        NaNi=[j for j in indices[i,1:].tolist() if j in RKNN[i]]
        NaN.append(NaNi)
    return NaN,indices


def modified_hamming_distance(y1, y2):
    """Compute the modified Hamming distance between two label vectors."""
    xor = np.logical_xor(y1, y2)
    or_ = np.logical_or(y1, y2)
    if np.sum(or_) == 0:
        return 0
    return np.sum(xor) / np.sum(or_)


def filter_pure_majority_categories(df1, df2, label_names,
                                    MinLabeldic, MajLabeldic,
                                    hamming_threshold=0.5,
                                    overlap_ratio_threshold=0.5):
    """Clean pure-majority groups in descending order of group size."""
    minority_labels = MinLabeldic.keys()
    filtered_df1 = df1.copy()
    filtered_df2 = df2.copy()

    removed_indices = set()

    pure_majority_groups = {}
    label_groups = defaultdict(list)

    for idx, row in df2.iterrows():
        label_tuple = tuple(row.values)
        label_groups[label_tuple].append(idx)

    for label_group, group_indices in label_groups.items():
        is_pure_majority = all(label_group[min_label] == 0
                               for min_label in minority_labels)
        if is_pure_majority:
            pure_majority_groups[label_group] = group_indices

    sorted_majority_labels = sorted(pure_majority_groups.items(),
                                    key=lambda x: len(x[1]),
                                    reverse=True)

    for label_group, group_indices in sorted_majority_labels:
        # Skip groups with ten or fewer instances.
        if len(group_indices) <= 10:
            continue

        current_df1 = df1[~df1.index.isin(removed_indices)]
        current_df2 = df2[~df2.index.isin(removed_indices)]

        current_group_indices = [idx for idx in group_indices if idx not in removed_indices]
        dfX_group = current_df1[current_df1.index.isin(current_group_indices)]
        dfY_group = current_df2[current_df2.index.isin(current_group_indices)]

        if len(dfX_group) <= 1:
            continue
        NaN, neighbor_indices = SearchNaN(dfX_group)
        group_noise_indices = []

        for i in range(len(NaN)):
            sample_idx = current_group_indices[i]

            # Only instances without mutual neighbors are candidates for removal.
            if not NaN[i]:
                neighbors = neighbor_indices[i, 1:]  # Exclude self

                other_samples_mask = ~current_df1.index.isin(current_group_indices)
                other_samples_X = current_df1[other_samples_mask].values
                other_samples_y = current_df2[other_samples_mask].values

                overlap_count = 0
                total_pairs = 0

                for neighbor in neighbors:
                    midpoint = (dfX_group.iloc[i].values + dfX_group.iloc[neighbor].values) / 2
                    radius = np.linalg.norm(dfX_group.iloc[i].values - dfX_group.iloc[neighbor].values) / 2

                    if len(other_samples_X) > 0:
                        distances = np.linalg.norm(other_samples_X - midpoint, axis=1)
                        nearby_indices = np.where(distances < radius)[0]

                        for idx in nearby_indices:
                            ham_dist = modified_hamming_distance(
                                dfY_group.iloc[i].values,
                                other_samples_y[idx])
                            if ham_dist > 0:
                                overlap_count += 1
                                break

                    total_pairs += 1

                if total_pairs > 0 and (overlap_count / total_pairs) > overlap_ratio_threshold:
                    group_noise_indices.append(sample_idx)
        removed_indices.update(group_noise_indices)

    filtered_df1 = filtered_df1[~filtered_df1.index.isin(removed_indices)]
    filtered_df2 = filtered_df2[~filtered_df2.index.isin(removed_indices)]

    return filtered_df1, filtered_df2


def MLHNAN(df1, df2, p, feature_names, label_names):
    """Clean and resample aligned feature and binary label DataFrames.

    p is the sampling ratio. Provide feature_names and label_names as ordered
    (name, type) pairs. Use 'NUMERIC' for features to interpolate. Each label
    must have positive and negative examples. Returns two DataFrames."""
    np.random.seed(10)

    MinLabeldic1, MajLabeldic1 = Labeltype(np.array(df1), np.array(df2), label_names)

    df1, df2 = filter_pure_majority_categories(df1, df2, label_names, MinLabeldic1, MajLabeldic1)
    original_df1, original_df2 = df1.copy(deep=True), df2.copy(deep=True)

    NewSample = int(df1.shape[0] * p)

    df1 = df1.reset_index(drop=True)
    df2 = df2.reset_index(drop=True)
    original_df1 = original_df1.reset_index(drop=True)
    original_df2 = original_df2.reset_index(drop=True)

    MLHNAN_new_X = df1.copy(deep=True)
    MLHNAN_target = df2.copy(deep=True)

    num_iterations = 10
    samples_per_iteration = max(1, NewSample // num_iterations)
    remaining_samples = NewSample

    for iteration in range(num_iterations):
        if remaining_samples <= 0:
            break

        current_samples = samples_per_iteration if iteration < num_iterations - 1 else remaining_samples
        remaining_samples -= current_samples

        # Recompute label frequencies after each round of synthesis.
        MinLabeldic, MajLabeldic = Labeltype(np.array(MLHNAN_new_X), np.array(MLHNAN_target), label_names)

        ImbalanceRatioMatrix, MeanIR, countmatrix = Imbalance(np.array(MLHNAN_new_X), np.array(MLHNAN_target))
        Imr = ImR(np.array(MLHNAN_new_X), np.array(MLHNAN_target))
        minImR = [(Imr[i]) for i in MinLabeldic.keys()]
        samplematrix = [math.ceil(i * current_samples / sum(minImR)) for i in minImR]

        # Use only cleaned original instances as seeds, grouped by label set.
        label_groups = defaultdict(list)
        for idx, row in original_df2.iterrows():
            label_tuple = tuple(row.values)
            label_groups[label_tuple].append(idx)

        percount = 0
        noisesample = []
        TotalNaN = []

        for tail_label in MinLabeldic.keys():
            pergenerate = samplematrix[percount]

            relevant_groups = [group for group in label_groups.keys() if group[tail_label] == 1]
            group_sizes = [len(label_groups[group]) for group in relevant_groups]
            total_existing = sum(group_sizes)

            if total_existing == 0:
                percount += 1
                continue

            group_ratios = [size / total_existing for size in group_sizes]

            base_samples = [round(pergenerate * ratio) for ratio in group_ratios]
            remaining = pergenerate - sum(base_samples)
            if remaining > 0:
                sorted_group_indices = np.argsort(group_sizes)
                for i in range(remaining):
                    group_idx = sorted_group_indices[i % len(sorted_group_indices)]
                    base_samples[group_idx] += 1

            samples_to_generate = dict(zip(relevant_groups, base_samples))

            for group, group_sample_count in samples_to_generate.items():
                if group_sample_count <= 0:
                    continue

                sub_index = label_groups[group]
                dfX = original_df1[original_df1.index.isin(sub_index)].reset_index(drop=True)
                dfy = original_df2[original_df2.index.isin(sub_index)].reset_index(drop=True)

                new_X = np.zeros((group_sample_count, dfX.shape[1]))
                target = np.zeros((group_sample_count, dfy.shape[1]))

                # Replicate a singleton without interpolation.
                if dfX.shape[0] == 1:
                    for i in range(group_sample_count):
                        for j in range(dfX.shape[1]):
                            if feature_names[j][1] == 'NUMERIC':
                                new_X[i, j] = dfX.iloc[0, j]
                            else:
                                new_X[i, j] = dfX.iloc[0, j]
                        for j in range(dfy.shape[1]):
                            target[i, j] = dfy.iloc[0, j]

                    dfnew_X = pd.DataFrame(new_X, columns=[x[0] for x in feature_names])
                    dftarget = pd.DataFrame(target, columns=[y[0] for y in label_names])
                    MLHNAN_new_X = pd.concat([MLHNAN_new_X, dfnew_X], axis=0).reset_index(drop=True)
                    MLHNAN_target = pd.concat([MLHNAN_target, dftarget], axis=0).reset_index(drop=True)
                    continue

                ENaN = SearchENaN(dfX)
                TotalNaN.append(sum([len(i) for i in ENaN]))
                W = [len(i) for i in ENaN]
                W = [elem for elem in W if elem != 0]
                list1 = [i for i in range(dfX.shape[0])]
                list2 = [index for index, value in enumerate(ENaN) if value == []]
                for i in list2:
                    noisesample.append(sub_index[i])
                list3 = list(set(list1) - set(list2))

                if len(list3) == 0:
                    continue

                sorted_tuples = sorted(zip(W, list3))
                list1_sorted, list3 = zip(*sorted_tuples)

                for i in range(group_sample_count):
                    seed = list3[i % len(list3)]
                    ref1 = ENaN[seed]
                    seed_labels = list(dfy.iloc[seed].values)
                    references = [ref for ref in ENaN[seed]
                                  if list(dfy.iloc[ref].values) == seed_labels]
                    random.shuffle(references)
                    synthesized = False

                    # Check the hypersphere against instances with other label sets.
                    majority_mask = ~original_df2.apply(lambda row: tuple(row.values) == group, axis=1)
                    majority_samples = original_df1[majority_mask]
                    majority_indices = original_df1.index[majority_mask]

                    for reference in references:
                        midpoint = (dfX.iloc[seed] + dfX.iloc[reference]) / 2
                        radius = np.linalg.norm(dfX.iloc[seed] - dfX.iloc[reference]) / 2

                        distances = np.linalg.norm(majority_samples - midpoint, axis=1)
                        has_majority = any(distances < radius)

                        if not has_majority:
                            for j in range(dfX.shape[1]):
                                rmd = np.random.random()
                                if feature_names[j][1] == 'NUMERIC':
                                    new_X[i, j] = dfX.iloc[seed, j] + rmd * (dfX.iloc[reference, j] - dfX.iloc[seed, j])
                                else:
                                    new_X[i, j] = dfX.iloc[seed, j]
                            for j in range(dfy.shape[1]):
                                target[i, j] = dfy.iloc[seed, j]
                            synthesized = True
                            break

                    # Copy the seed when no candidate passes the boundary check.
                    if not synthesized:
                        distances_to_majority = np.linalg.norm(dfX.iloc[seed] - majority_samples, axis=1)
                        nearest_local_index = np.argmin(distances_to_majority)
                        nearest_majority_index = majority_indices[nearest_local_index]

                        for j in range(dfX.shape[1]):
                            rmd = np.random.random()
                            if feature_names[j][1] == 'NUMERIC':
                                new_X[i, j] = dfX.iloc[seed, j]
                            else:
                                new_X[i, j] = dfX.iloc[seed, j]
                        for j in range(dfy.shape[1]):
                            target[i, j] = dfy.iloc[seed, j]

                dfnew_X = pd.DataFrame(new_X, columns=[x[0] for x in feature_names])
                dftarget = pd.DataFrame(target, columns=[y[0] for y in label_names])
                MLHNAN_new_X = pd.concat([MLHNAN_new_X, dfnew_X], axis=0).reset_index(drop=True)
                MLHNAN_target = pd.concat([MLHNAN_target, dftarget], axis=0).reset_index(drop=True)

            percount += 1

    return MLHNAN_new_X, MLHNAN_target
