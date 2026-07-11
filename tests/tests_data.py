import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import pandas as pd
import numpy as np
import torch.nn as nn
import torch
import pytest

from src.data import (
    load_and_split, 
    scale_features, 
    get_gan_training_data,
    generate_fake_frauds
)

# ===============================
# fixture 
# ===============================

@pytest.fixture
def dummy_data_path(tmp_path):
    np.random.seed(42)
    n_samples = 10000
    n_frauds = 17  # 0.17%
    n_normal = n_samples - n_frauds
    
    df = pd.DataFrame({
        'V1': np.random.randn(n_samples),
        'V2': np.random.randn(n_samples) * 5 + 2,
        'Class': [0] * n_normal + [1] * n_frauds
    })
    
    filepath = tmp_path / "dummy_creditcard.csv"
    df.to_csv(filepath, index=False)
    
    return filepath

class DummyGenerator(nn.Module):
    def __init__(self, latent_dim, output_dim):
        super().__init__()
        self.net = nn.Linear(latent_dim, output_dim)
        
    def forward(self, x):
        return self.net(x)

# ===============================
# tests 
# ===============================

def test_load_and_split_stratification(dummy_data_path):
    X_train, X_test, y_train, y_test = load_and_split(
        dummy_data_path, 
        target_col='Class', 
        test_size=0.2, 
        random_state=42
    )
    
    assert len(X_train) == 8000
    assert len(X_test) == 2000
    
    train_fraud_ratio = y_train.sum() / len(y_train)
    test_fraud_ratio = y_test.sum() / len(y_test)

    assert np.isclose(train_fraud_ratio, 0.0017, atol=1e-3)
    assert np.isclose(test_fraud_ratio, 0.0017, atol=1e-3)

def test_get_gan_training_data(dummy_data_path):
    X_train, X_test, y_train, _ = load_and_split(dummy_data_path)
    X_train_scaled, _ = scale_features(X_train, X_test)
    
    X_train_frauds = get_gan_training_data(X_train_scaled, y_train)
    
    assert len(X_train_frauds) == y_train.sum()
    assert X_train_frauds.shape[1] == X_train.shape[1]

def test_generate_fake_frauds():
    latent_dim = 10
    output_dim = 5
    num_samples = 100
    device = torch.device("cpu")
    
    generator = DummyGenerator(latent_dim, output_dim)
    
    fake_frauds = generate_fake_frauds(generator, num_samples, latent_dim, device)
    
    assert isinstance(fake_frauds, np.ndarray)
    assert fake_frauds.shape == (num_samples, output_dim)