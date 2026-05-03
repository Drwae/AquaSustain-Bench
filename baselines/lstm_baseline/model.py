"""
baselines/lstm_baseline/model.py
=================================
AquaSustain-Bench Task 1 Baseline: Bidirectional LSTM for 72-h DO/TAN forecasting.

Architecture matches the Bi-LSTM described in AquaSync-RAS (companion paper 4):
  - 3 stacked bidirectional LSTM layers: [256, 128, 64] units
  - Dropout 0.20 after each layer
  - Batch normalisation after each layer
  - Adam optimiser, lr=1e-3, patience 10
  - Input: 8 WQ parameters × 72 h history (288 steps at 15-min resolution)
  - Output: 6 WQ parameters × 72 h forecast (288 horizon steps)

Benchmark result (Task 1, paper Table 5):
  Site A RMSE: 0.67 mg/L | Site B: 0.54 mg/L | Site C: 1.51 mg/L | Fleet: 0.91 mg/L
  Skill Score: 0.49
"""

import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class BidirectionalLSTM(nn.Module if TORCH_AVAILABLE else object):
    """
    Bidirectional LSTM water quality forecasting model.

    Parameters
    ----------
    n_input_params  : number of input sensor parameters (default 6)
    n_output_params : number of output forecast parameters (default 6)
    n_input_steps   : number of historical timesteps (default 288 = 72 h)
    n_output_steps  : number of forecast timesteps (default 288 = 72 h)
    hidden_sizes    : LSTM hidden dimensions per layer (default [256, 128, 64])
    dropout         : dropout rate (default 0.20)
    """

    def __init__(self, n_input_params: int = 6,
                 n_output_params: int = 6,
                 n_input_steps: int = 288,
                 n_output_steps: int = 288,
                 hidden_sizes = None,
                 dropout: float = 0.20):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required: pip install torch")
        super().__init__()

        if hidden_sizes is None:
            hidden_sizes = [256, 128, 64]

        self.n_input_params  = n_input_params
        self.n_output_params = n_output_params
        self.n_input_steps   = n_input_steps
        self.n_output_steps  = n_output_steps

        # Bidirectional LSTM stack
        self.lstm_layers = nn.ModuleList()
        self.bn_layers   = nn.ModuleList()
        in_dim = n_input_params
        for i, h in enumerate(hidden_sizes):
            self.lstm_layers.append(
                nn.LSTM(in_dim, h, batch_first=True, bidirectional=True))
            self.bn_layers.append(nn.BatchNorm1d(h * 2))
            in_dim = h * 2

        self.dropout  = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_sizes[-1] * 2,
                                  n_output_params * n_output_steps)

    def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """
        Parameters
        ----------
        x : (B, T_in, n_input_params)

        Returns
        -------
        (B, T_out, n_output_params)
        """
        h = x
        for lstm, bn in zip(self.lstm_layers, self.bn_layers):
            h, _ = lstm(h)                             # (B, T, 2*hidden)
            h = bn(h.permute(0, 2, 1)).permute(0, 2, 1)
            h = self.dropout(h)

        last_hidden = h[:, -1, :]                      # (B, 2*hidden_last)
        out = self.out_proj(last_hidden)               # (B, T_out * n_out)
        out = out.view(-1, self.n_output_steps, self.n_output_params)
        return out


class LSTMBaseline:
    """
    Training wrapper for the Bi-LSTM baseline.

    Usage
    -----
    >>> model = LSTMBaseline()
    >>> model.fit(train_x, train_y, val_x, val_y)
    >>> preds = model.predict(test_x)
    >>> rmse = model.evaluate(preds, test_y)
    """

    # Hyperparameters from AquaSync-RAS companion paper
    HPARAMS = {
        'hidden_sizes':    [256, 128, 64],
        'dropout':         0.20,
        'lr_init':         1e-3,
        'lr_decay_factor': 0.5,
        'lr_patience':     10,
        'batch_size':      256,
        'max_epochs':      200,
        'early_stop_patience': 20,
    }

    def __init__(self, n_input_params: int = 6, n_output_params: int = 6,
                 n_steps_in: int = 288, n_steps_out: int = 288,
                 device: str = 'cpu'):
        self.device = device
        if TORCH_AVAILABLE:
            self.model = BidirectionalLSTM(
                n_input_params, n_output_params,
                n_steps_in, n_steps_out,
                self.HPARAMS['hidden_sizes'],
                self.HPARAMS['dropout']
            ).to(device)
        else:
            self.model = None

    def fit(self, train_x: np.ndarray, train_y: np.ndarray,
            val_x: np.ndarray, val_y: np.ndarray) -> 'LSTMBaseline':
        """Train with Adam + ReduceLROnPlateau + early stopping."""
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required: pip install torch")

        import torch
        from torch.utils.data import TensorDataset, DataLoader

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.HPARAMS['lr_init'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=self.HPARAMS['lr_patience'],
            factor=self.HPARAMS['lr_decay_factor'])
        criterion = torch.nn.MSELoss()

        tx = torch.tensor(train_x, dtype=torch.float32)
        ty = torch.tensor(train_y, dtype=torch.float32)
        loader = DataLoader(TensorDataset(tx, ty),
                            batch_size=self.HPARAMS['batch_size'],
                            shuffle=False)   # NO SHUFFLE — preserve temporal order

        best_val = float('inf')
        patience_count = 0

        for epoch in range(self.HPARAMS['max_epochs']):
            self.model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                pred = self.model(xb.to(self.device))
                loss = criterion(pred, yb.to(self.device))
                loss.backward()
                optimizer.step()

            # Validation
            self.model.eval()
            with torch.no_grad():
                vx = torch.tensor(val_x, dtype=torch.float32).to(self.device)
                vy = torch.tensor(val_y, dtype=torch.float32).to(self.device)
                val_loss = criterion(self.model(vx), vy).item()

            scheduler.step(val_loss)

            if val_loss < best_val:
                best_val = val_loss
                patience_count = 0
                self._best_state = {k: v.clone()
                                    for k, v in self.model.state_dict().items()}
            else:
                patience_count += 1
                if patience_count >= self.HPARAMS['early_stop_patience']:
                    break

        # Restore best weights
        if hasattr(self, '_best_state'):
            self.model.load_state_dict(self._best_state)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Run inference. Returns (N, T_out, n_params)."""
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required: pip install torch")
        import torch
        self.model.eval()
        with torch.no_grad():
            tx = torch.tensor(x, dtype=torch.float32).to(self.device)
            return self.model(tx).cpu().numpy()

    def evaluate(self, predictions: np.ndarray,
                 targets: np.ndarray) -> float:
        """Return DO RMSE at 72 h (primary Task 1 metric)."""
        do_pred = predictions[:, -1, 0]    # last horizon step, DO channel
        do_true = targets[:, -1, 0]
        return float(np.sqrt(np.mean((do_pred - do_true) ** 2)))
