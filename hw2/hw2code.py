import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    x = np.asarray(feature_vector, dtype=float)
    y = np.asarray(target_vector)
    if len(x) != len(y):
        raise ValueError('Размеры признака и целевой переменной должны совпадать')
    if len(x) < 2:
        return np.array([]), np.array([]), None, None
    order = np.argsort(x, kind='stable')
    x, y = x[order], y[order]
    borders = np.flatnonzero(x[:-1] < x[1:])
    if not len(borders):
        return np.array([]), np.array([]), None, None
    thresholds = (x[borders] + x[borders + 1]) / 2
    n = len(y)
    n_l = borders + 1
    n_r = n - n_l
    pos = np.cumsum(y == 1)
    pos_l = pos[borders]
    pos_r = pos[-1] - pos_l
    ginis = -2.0 / n * (pos_l * (n_l - pos_l) / n_l +
                        pos_r * (n_r - pos_r) / n_r)
    best = np.flatnonzero(np.isclose(ginis, ginis.max(), rtol=0, atol=1e-14))[0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        if any(t not in ('real', 'categorical') for t in feature_types):
            raise ValueError('There is unknown feature type')
        self._tree = {}

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n = len(sub_y)
        majority = int(np.sum(sub_y == 1) > n / 2)
        leaf_size = self._leaf_size
        if (np.all(sub_y == sub_y[0]) or n < self._split_size or
                n < 2 * leaf_size or
                (self.max_depth is not None and depth >= self.max_depth)):
            node.update(type='terminal', **{'class': majority})
            return

        feature_best, threshold_best, gini_best, split_best = None, None, -np.inf, None
        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            values = sub_X[:, feature]
            if feature_type == 'categorical':
                categories, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
                clicks = np.bincount(inverse, weights=sub_y, minlength=len(categories))
                order = np.argsort(clicks / counts, kind='stable')
                ranks = np.empty(len(categories), dtype=int)
                ranks[order] = np.arange(len(categories))
                feature_vector = ranks[inverse]
            else:
                feature_vector = values.astype(float)
            if np.all(feature_vector == feature_vector[0]):
                continue
            thresholds, ginis, threshold, gini = find_best_split(feature_vector, sub_y)
            if not len(thresholds):
                continue
            if leaf_size > 1:
                left_counts = np.searchsorted(np.sort(feature_vector), thresholds, side='left')
                valid = (left_counts >= leaf_size) & (n - left_counts >= leaf_size)
                if not valid.any():
                    continue
                indices = np.flatnonzero(valid)
                best_value = ginis[indices].max()
                idx = indices[np.flatnonzero(np.isclose(ginis[indices], best_value, rtol=0, atol=1e-14))[0]]
                threshold, gini = thresholds[idx], ginis[idx]
            if gini > gini_best + 1e-14:
                feature_best, gini_best = feature, gini
                split_best = feature_vector < threshold
                threshold_best = (threshold if feature_type == 'real'
                                  else set(categories[ranks < threshold]))
        if feature_best is None:
            node.update(type='terminal', **{'class': majority})
            return
        node.update(type='nonterminal', feature_split=feature_best, left_child={}, right_child={})
        if self.feature_types[feature_best] == 'real':
            node['threshold'] = threshold_best
        else:
            node['categories_split'] = threshold_best
        self._fit_node(sub_X[split_best], sub_y[split_best], node['left_child'], depth + 1)
        self._fit_node(sub_X[~split_best], sub_y[~split_best], node['right_child'], depth + 1)

    def _predict_node(self, x, node):
        if node['type'] == 'terminal':
            return node['class']
        feature = node['feature_split']
        if self.feature_types[feature] == 'real':
            left = x[feature] < node['threshold']
        else:
            left = x[feature] in node['categories_split']
        return self._predict_node(x, node['left_child'] if left else node['right_child'])

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError('Некорректные размеры X или y')
        if X.shape[1] != len(self.feature_types):
            raise ValueError('Нужно задать тип каждого признака')
        self.classes_, encoded = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError('Дерево предназначено для бинарной классификации')
        self.n_features_in_ = X.shape[1]
        def sample_limit(value, default, minimum):
            if value is None:
                return default
            if isinstance(value, (float, np.floating)):
                if not 0 < value <= 1:
                    raise ValueError('Доля объектов должна быть в (0, 1]')
                return max(minimum, int(np.ceil(value * len(y))))
            if not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError('Некорректное ограничение числа объектов')
            return int(value)
        if self.max_depth is not None and (not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 1):
            raise ValueError('max_depth должен быть положительным целым числом')
        self._leaf_size = sample_limit(self.min_samples_leaf, 1, 1)
        self._split_size = sample_limit(self.min_samples_split, 2, 2)
        self._tree = {}
        self._fit_node(X, encoded, self._tree)
        return self

    def predict(self, X):
        if not self._tree:
            raise ValueError('Сначала обучить дерево')
        indices = np.array([self._predict_node(x, self._tree) for x in np.asarray(X)], dtype=int)
        return self.classes_[indices]

    def get_depth(self):
        def depth(node):
            return 0 if node['type'] == 'terminal' else 1 + max(depth(node['left_child']), depth(node['right_child']))
        return depth(self._tree)
