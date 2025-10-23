import random
from collections import *

import numpy as np
import pandas as pd


class MyBoostReg:

    def __init__(
            self,
            n_estimators: int = 10,
            learning_rate=0.1,
            max_depth: int = 5,
            min_samples_split: int = 2,
            max_leafs: int = 20,
            max_features: float = 0.8,
            max_samples: float = 0.8,
            loss: str = "MSE",
            reg: float = 0,
            metric: str = None,
            bins: int = None,
            random_state: int = 42
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_leafs = max_leafs
        self.max_features = max_features
        self.max_samples = max_samples
        self.bins = bins
        self.loss = loss
        self.metric = metric
        self.best_score = float("inf")
        self.random_state = random_state
        self.pred_0 = 0.0
        self.trees = []
        self.leafs_cnt = 0
        self.reg = reg
        self.fi = defaultdict(float)

    def fit(
            self,
            X: pd.DataFrame,
            y: pd.Series,
            X_eval: pd.DataFrame = None,
            y_eval: pd.Series = None,
            early_stopping: int = None,
            verbose: int = None
    ):
        random.seed(self.random_state)

        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)

        self.get_start_value(y)
        old_pred = np.ones(len(X)) * self.pred_0
        stop_counter = 0
        best_iteration = 0

        if self.metric == "R2":
            self.best_score = -float("inf")
        else:
            self.best_score = float("inf")

        for i in range(1, self.n_estimators + 1):
            if verbose is not None and i % verbose == 0:
                loss_str = f"LOSS[{self.loss}]: {self.get_loss_function(y, old_pred)}"
                if self.metric is not None:
                    loss_str += f" | {self.metric}: {self.get_metric_value(y, old_pred)}"
                print(loss_str)

            dis_gradient = self.get_gradient(y, old_pred)

            cols_smpl_cnt = round(len(X.columns) * self.max_features)
            rows_smpl_cnt = round(len(X) * self.max_samples)

            cols_idx = random.sample(range(len(X.columns)), cols_smpl_cnt)
            rows_idx = random.sample(range(len(X)), rows_smpl_cnt)

            X_train = X.iloc[rows_idx, cols_idx]
            y_train = pd.Series(dis_gradient[rows_idx], index=X_train.index)

            model = MyTreeReg(self.max_depth, self.min_samples_split, self.max_leafs, self.bins, len(y))
            model.fit(X_train, pd.Series(y_train))
            self.deep_tree(model, y, old_pred)

            pred = model.predict(X)
            if not callable(self.learning_rate):
                old_pred += self.learning_rate * pred
            else:
                old_pred += self.learning_rate(i) * pred
            self.trees.append(model)

            if X_eval is not None and y_eval is not None and early_stopping is not None:
                pred_eval = self.predict(X_eval)
                score_eval = self.get_score(y_eval, pred_eval)
                if self.is_better(score_eval, self.best_score):
                    self.best_score = score_eval
                    stop_counter = 0
                    best_iteration = len(self.trees)
                else:
                    stop_counter += 1

                if stop_counter >= early_stopping:
                    self.trees = self.trees[:best_iteration]
                    break

        for feature in X.columns:
            res = 0
            for tree in self.trees:
                res += tree.fi[feature]
            self.fi[feature] = float(res)

    def deep_tree(self, tree: 'MyTreeReg', y: pd.Series, old_pred: np.ndarray):
        reg_value = self.leafs_cnt

        def recurse(node: TreeNode):
            if node.is_leave():
                y_true = y.iloc[node.indices].values
                y_pred = old_pred[node.indices]
                residual = y_true - y_pred
                self.leafs_cnt += 1
                if self.loss == "MAE":
                    node.value = float(np.median(residual)) + reg_value * self.reg
                else:
                    node.value = float(np.mean(residual)) + reg_value * self.reg

            else:
                recurse(node.left_node)
                recurse(node.right_node)

        recurse(tree.root)

    def get_start_value(self, y: pd.Series):
        if self.loss == "MAE":
            self.pred_0 = float(np.median(y))
        else:
            self.pred_0 = float(np.mean(y))

    def predict(self, X: pd.DataFrame):
        scores = np.ones(len(X)) * self.pred_0

        if not callable(self.learning_rate):
            trees_sum = np.sum([tree.predict(X) for tree in self.trees], axis=0)
            scores += self.learning_rate * trees_sum
        else:
            for i, tree in enumerate(self.trees, start=1):
                lr = self.learning_rate(i)
                scores += tree.predict(X) * lr

        return scores

    def is_better(self, new_score, best_score):
        if self.metric == "R2":
            return new_score > best_score
        else:
            return new_score < best_score

    def get_score(self, y_true: pd.Series, y_pred: pd.Series):
        if self.metric is not None:
            return self.get_metric_value(y_true, y_pred)
        else:
            return self.get_loss_function(y_true, y_pred)

    def get_loss_function(self, y_true: np.array, y_pred: np.array):
        if isinstance(y_true, pd.Series):
            y_true = y_true.values
        if isinstance(y_pred, pd.Series):
            y_pred = y_pred.values
        if self.loss == "MSE":
            return np.mean((y_true - y_pred) ** 2)
        else:
            return np.mean(np.abs(y_true - y_pred))

    def get_gradient(self, y_true: np.array, y_pred: np.array):
        if isinstance(y_true, pd.Series):
            y_true = y_true.values
        if isinstance(y_pred, pd.Series):
            y_pred = y_pred.values
        if self.loss == "MSE":
            return 2 * (y_true - y_pred)
        else:
            return np.sign(y_true - y_pred)

    def get_metric_value(self, y_true: pd.Series, y_pred: pd.Series):
        if isinstance(y_true, pd.Series):
            y_true = y_true.values
        if isinstance(y_pred, pd.Series):
            y_pred = y_pred.values

        if self.metric == "MSE":
            return self.get_mse(y_true, y_pred)
        if self.metric == "MAE":
            return self.get_mae(y_true, y_pred)
        if self.metric == "RMSE":
            return self.get_rmse(y_true, y_pred)
        if self.metric == "R2":
            return self.get_r2(y_true, y_pred)
        if self.metric == "MAPE":
            return self.get_mape(y_true, y_pred)

    def get_mse(self, y_true: pd.Series, y_pred: pd.Series):
        return np.sum((y_true - y_pred) ** 2) / len(y_true)

    def get_mae(self, y_true: pd.Series, y_pred: pd.Series):
        return np.sum(np.abs(y_true - y_pred)) / len(y_true)

    def get_rmse(self, y_true: pd.Series, y_pred: pd.Series):
        return np.sqrt(self.get_mse(y_true, y_pred))

    def get_r2(self, y_true: pd.Series, y_pred: pd.Series):
        return 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)

    def get_mape(self, y_true: pd.Series, y_pred: pd.Series):
        return 100 * np.sum(np.abs((y_true - y_pred) / y_true)) / len(y_true)


class TreeNode:
    def __init__(
            self,
            feature: str = None,
            split_value: float = None,
            left_node: 'TreeNode' = None,
            right_node: 'TreeNode' = None,
            depth: int = 0,
            value: float = None,
            indices: np.ndarray = None
    ):
        self.feature = feature
        self.split_value = split_value
        self.left_node = left_node
        self.right_node = right_node
        self.depth = depth
        self.value = value
        self.indices = indices

    def is_leave(self):
        return self.value is not None


class MyTreeReg:

    def __init__(
            self,
            max_depth: int = 5,
            min_samples_split: int = 2,
            max_leafs: int = 20,
            bins: int = None,
            n: int = 0,

    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_leafs = max_leafs
        self.root = None
        self.bins = bins
        self.n = n
        self.histogram = {}
        self.fi = defaultdict(int)
        self.leafs_cnt = 0
        self.sum = 0
        self.features = []

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self._build_histogram(X)
        self.features = np.array(list(X.columns))
        self.root = self._build_tree(0, X, y, self.max_leafs)

    def _build_histogram(self, X: pd.DataFrame):
        if self.bins is None:
            return
        for feature in X.columns:
            unique_values = np.sort(X[feature].unique())
            if len(unique_values) <= self.bins - 1:
                split_points = (unique_values[1:] + unique_values[:-1]) / 2
                self.histogram[feature] = np.array(split_points)
            else:
                self.histogram[feature] = np.histogram(X[feature].values, bins=self.bins)[1][1:-1]

    def _get_split_points(self, X: pd.DataFrame, feature: str):
        if self.bins is None:
            unique_values = np.sort(X[feature].unique())
            return np.array((unique_values[1:] + unique_values[:-1]) / 2)
        else:
            return self.histogram[feature]

    def _get_feature_importance(self, y, left_y, right_y):
        left_mse = self.get_mse(left_y)
        right_mse = self.get_mse(right_y)
        return len(y) / self.n * (
                self.get_mse(y) - len(left_y) * left_mse / len(y) - len(right_y) * right_mse / len(y))

    def predict(self, X: pd.DataFrame):
        res = []
        for _, row in X[self.features].iterrows():
            curr: TreeNode = self.root
            while not curr.is_leave():
                if row[curr.feature] <= curr.split_value:
                    curr = curr.left_node
                else:
                    curr = curr.right_node
            res.append(curr.value)
        return np.array(res)

    def _build_tree(self, depth: int, X: pd.DataFrame, y: pd.Series, leaves_available: int) -> TreeNode:
        if (depth != 0 and leaves_available <= 1) or depth == self.max_depth or len(
                y) < self.min_samples_split or y.nunique() == 1:
            return self.build_leaf(y, X.index)

        feature, split_point, _ = self.get_best_split(X, y)
        if feature is None:
            return self.build_leaf(y, X.index)

        left_idx = X[X[feature] <= split_point].index
        right_idx = X[X[feature] > split_point].index
        if len(left_idx) == 0 or len(right_idx) == 0:
            return self.build_leaf(y, X.index)

        left_share = max(1, leaves_available - 1)
        left_node = self._build_tree(depth + 1, X.loc[left_idx], y.loc[left_idx], left_share)

        left_used = self.count_leafs(left_node)
        right_share = max(1, leaves_available - left_used)
        right_node = self._build_tree(depth + 1, X.loc[right_idx], y.loc[right_idx], right_share)
        self.fi[feature] += self._get_feature_importance(y, y.loc[left_idx], y.loc[right_idx])

        return TreeNode(
            feature=feature,
            split_value=split_point,
            left_node=left_node,
            right_node=right_node,
            depth=depth,
            indices=X.index
        )

    def count_leafs(self, node: TreeNode = None):
        if node is None:
            node = self.root
        if node.is_leave():
            return 1
        return self.count_leafs(node.left_node) + self.count_leafs(node.right_node)

    def build_leaf(self, y: pd.Series, idx: pd.Index):
        self.leafs_cnt += 1
        val = float(np.mean(y))
        self.sum += val
        return TreeNode(
            value=val,
            indices=idx
        )

    def get_best_split(self, X: pd.DataFrame, y: pd.Series):
        best_res = ("Feature name", -1, -1)
        for feature in X.columns:
            sorted_idx = X[feature].sort_values().index
            n = len(y)

            sorted_X: pd.DataFrame = X.loc[sorted_idx]
            sorted_y = y.loc[sorted_idx]

            split_points = self._get_split_points(X, feature)
            for split_point in split_points:
                y1 = sorted_y[sorted_X[feature] <= split_point]
                y2 = sorted_y[sorted_X[feature] > split_point]

                s0 = np.var(y)
                s1 = np.var(y1)
                s2 = np.var(y2)

                s = s0 - len(y1) / n * s1 - len(y2) / n * s2
                if s > best_res[-1]:
                    best_res = (feature, split_point, s)
        return best_res

    def get_mse(self, y: pd.Series):
        n = len(y)
        if n <= 1:
            return 0.0
        y_arr = y.values.astype(float)
        mu = np.mean(y_arr)
        return np.sum((y_arr - mu) ** 2) / n

    def print_tree(self):
        self._recursive_print_tree(self.root, 1)
        print(self.leafs_cnt)
        print(self.sum)

    def _recursive_print_tree(self, root: TreeNode, depth, side: str = ""):
        if root is None:
            return
        if root.is_leave():
            print(f"{' ' * depth}{side} = {root.value}")
        else:
            print(f"{' ' * depth}{root.feature} | {root.split_value}")
            self._recursive_print_tree(root.left_node, depth + 1, "left")
            self._recursive_print_tree(root.right_node, depth + 1, "right")
