import numpy as np

class EdgeNeuralRegressor:
    """
    Edge-Resident Proximal Regressor for Regional Farm Clients in AgriFed-Yield.
    Implements:
      - Localized empirical risk minimization with FedProx / FedAgri-Opt proximal term:
        min_w ||X_k w - y_k||^2 + alpha ||w||^2 + mu ||w - w_global||^2
      - Closed-form analytical solution:
        (X_k^T X_k + (alpha + mu) * I) w = X_k^T y_k + mu * w_global
      - Guarantees 100% farm-level data sovereignty (raw telemetry never leaves the edge node).
    """
    def __init__(self, alpha=5.0, mu=2.0, random_seed=42):
        self.alpha = alpha
        self.mu = mu
        self.random_seed = random_seed
        self.coef = None
        self.intercept = 0.0

    def get_weights(self):
        """Returns deep copy of edge model parameter tensors"""
        return {
            'coef': np.copy(self.coef) if self.coef is not None else None,
            'intercept': float(self.intercept)
        }

    def set_weights(self, weights):
        """Initializes / updates model with global coordinator parameters"""
        self.coef = np.copy(weights['coef'])
        self.intercept = float(weights['intercept'])

    def local_train(self, X, y, global_w=None):
        """
        Train locally on private edge farm dataset using regularized proximal ERM.
        """
        n, d = X.shape
        if global_w is None or global_w['coef'] is None:
            g_w = np.zeros(d)
        else:
            g_w = global_w['coef']
            
        XtX = np.dot(X.T, X)
        Xty = np.dot(X.T, y)
        
        # Exact proximal closed-form solution
        A = XtX + (self.alpha + self.mu) * np.eye(d)
        rhs = Xty + self.mu * g_w
        
        self.coef = np.linalg.solve(A, rhs)
        self.intercept = float(np.mean(y - np.dot(X, self.coef)))
        
        # Local loss calculation
        preds = self.predict(X)
        local_mse = float(np.mean((preds - y) ** 2))
        return local_mse

    def predict(self, X):
        """Edge inference"""
        if self.coef is None:
            return np.zeros(X.shape[0])
        return np.dot(X, self.coef) + self.intercept

    def count_parameters(self):
        if self.coef is None:
            return 0
        return self.coef.size + 1
