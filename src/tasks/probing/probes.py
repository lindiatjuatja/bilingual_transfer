import pandas as pd

from sklearn.linear_model import LogisticRegression

class LinearClassProbe:
    def __init__(
        self,
        seed: int = 42,
    ):
        self.seed = seed
        self.type = type
        self.metric = "accuracy"
    
    def train_and_eval(
        self,
        X_train,
        y_train,
        X_test,
        y_test,
        **kwargs
    ):
        """
        Trains and evaluates a linear probe (logistic regression).
        Can pass in multiple test datasets as lists of arrays.
        Args:
            X_train: {array-like, sparse matrix} of shape (n_samples, n_features) 
                Input data.
            y_train: array-like of shape (n_samples,) or (n_samples, n_targets)
                Input data, target values. 
            X_test: {list of arrays, array-like}
            y_test: {list of arrays, array-like}
        """
        clf = LogisticRegression(random_state=self.seed, max_iter=1000, n_jobs=-1, **kwargs).fit(X_train ,y_train)
        self.clf = clf

        if isinstance(X_test, list):
            assert isinstance(y_test, list), \
                "Both X_test and y_test should be lists if passing multiple eval datasets."
        else:
            X_test = [X_test]
            y_test = [y_test]
        
        overall_acc = {}
        chance_acc = {}
        pred_df_list = []
        for i, (X, y) in enumerate(zip(X_test, y_test)):
            preds = clf.predict(X)
            df = pd.DataFrame({
                "pred": preds,
                "gold": y.tolist() if not isinstance(y, list) else y,
            })
            pred_df_list.append(df)
            overall_acc[i] = clf.score(X, y)
            chance_acc[i] = df['gold'].value_counts(normalize=True).max()

        results = {
            "probe_acc": overall_acc,
            "chance_acc": chance_acc,
        }
        return results, pred_df_list
