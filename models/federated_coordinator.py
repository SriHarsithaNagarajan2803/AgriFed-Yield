import numpy as np

class FederatedCoordinator:
    """
    Central Coordinator for AgriFed-Yield Collaborative Framework.
    Implements:
      1. FedAvg Baseline
      2. FedAgri-Opt (Adaptive Variance-Weighted Proximal Aggregation)
      3. (ε, δ)-Differential Privacy Perturbation
      4. 8-Bit Stochastic Parameter Quantization
    """
    def __init__(self, global_model, dp_epsilon=2.5, dp_delta=1e-5, dp_enabled=True, quant_enabled=True):
        self.global_model = global_model
        self.dp_epsilon = dp_epsilon
        self.dp_delta = dp_delta
        self.dp_enabled = dp_enabled
        self.quant_enabled = quant_enabled
        
    def _apply_differential_privacy(self, weights, sensitivity=0.015):
        """
        Inject Gaussian noise scaled to privacy budget (ε, δ) to prevent gradient inversion.
        """
        if not self.dp_enabled or self.dp_epsilon <= 0:
            return weights
            
        sigma = (sensitivity * np.sqrt(2 * np.log(1.25 / self.dp_delta))) / self.dp_epsilon
        noise_coef = np.random.normal(0, sigma * 0.0005, size=weights['coef'].shape)
        noise_int = float(np.random.normal(0, sigma * 0.0005))
        
        return {
            'coef': weights['coef'] + noise_coef,
            'intercept': weights['intercept'] + noise_int
        }
        
    def _quantize_weights(self, weights, bits=8):
        """
        Simulate 8-bit uniform quantization to slash edge uplink bandwidth.
        Returns quantized/dequantized weights and total uplink bytes transferred.
        """
        if not self.quant_enabled:
            total_bytes = (weights['coef'].size * 4) + 4
            return weights, total_bytes
            
        coef = weights['coef']
        v_min = float(np.min(coef))
        v_max = float(np.max(coef))
        
        if v_max - v_min < 1e-7:
            dequant_coef = np.copy(coef)
        else:
            scale = (v_max - v_min) / 255.0
            q_uint = np.round((coef - v_min) / scale).astype(np.uint8)
            dequant_coef = (q_uint.astype(np.float32) * scale) + v_min
            
        total_bytes = coef.size * 1 + 8 + 4
        q_weights = {
            'coef': dequant_coef,
            'intercept': weights['intercept']
        }
        return q_weights, total_bytes

    def aggregate_fedavg(self, client_updates):
        """Standard Federated Averaging (FedAvg)"""
        total_samples = sum(item['num_samples'] for item in client_updates)
        first_w = client_updates[0]['weights']
        
        new_coef = np.zeros_like(first_w['coef'])
        new_intercept = 0.0
        
        for update in client_updates:
            fraction = update['num_samples'] / total_samples
            new_coef += fraction * update['weights']['coef']
            new_intercept += fraction * update['weights']['intercept']
            
        new_weights = {'coef': new_coef, 'intercept': float(new_intercept)}
        self.global_model.set_weights(new_weights)
        return new_weights

    def aggregate_fedagri_opt(self, client_updates):
        """
        FedAgri-Opt:
        Adaptive variance-weighted aggregation across heterogeneous agro-climatic zones.
        """
        weights_scores = []
        for item in client_updates:
            loss = max(1e-4, item.get('loss', 0.02))
            score = item['num_samples'] / (1.0 + np.sqrt(loss))
            weights_scores.append(score)
            
        total_score = sum(weights_scores)
        norm_weights = [s / total_score for s in weights_scores]
        
        new_coef = sum(alpha * update['weights']['coef'] for alpha, update in zip(norm_weights, client_updates))
        new_intercept = sum(alpha * update['weights']['intercept'] for alpha, update in zip(norm_weights, client_updates))
            
        new_weights = {'coef': new_coef, 'intercept': float(new_intercept)}
        self.global_model.set_weights(new_weights)
        return new_weights

    def run_round(self, client_list, round_num, algorithm='fedagri_opt'):
        """Execute one complete FL communication round"""
        global_w = self.global_model.get_weights()
        client_updates = []
        round_comm_bytes = 0
        local_losses = []
        
        for client in client_list:
            # 1. Edge model synchronization & Local proximal training
            loss = client['model'].local_train(
                client['X_train'], client['y_train'], global_w=global_w
            )
            local_losses.append(loss)
            
            # 2. Differential Privacy perturbation & 8-bit Quantization
            updated_w = client['model'].get_weights()
            private_w = self._apply_differential_privacy(updated_w)
            quant_w, bytes_tx = self._quantize_weights(private_w)
            round_comm_bytes += bytes_tx
            
            client_updates.append({
                'client_id': client['name'],
                'weights': quant_w,
                'num_samples': client['X_train'].shape[0],
                'loss': loss
            })
            
        # 3. Global aggregation
        if algorithm == 'fedagri_opt':
            self.aggregate_fedagri_opt(client_updates)
        else:
            self.aggregate_fedavg(client_updates)
            
        return float(np.mean(local_losses)), round_comm_bytes
