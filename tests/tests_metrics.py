import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np

from src.metrics import (
    evaluate_distributions, 
    evaluate_correlations
)

def test_evaluate_distributions_identical():
    real_data = np.random.randn(1000, 5)
    fake_data = real_data.copy()  # Clone parfait
    
    avg_ks, ks_scores = evaluate_distributions(real_data, fake_data)
    
    # same data, so its must be 0
    assert np.isclose(avg_ks, 0.0)
    assert all(np.isclose(score, 0.0) for score in ks_scores)

def test_evaluate_distributions_completely_different():
    real_data = np.random.normal(loc=0.0, scale=1.0, size=(1000, 5))
    fake_data = np.random.normal(loc=100.0, scale=1.0, size=(1000, 5))
    
    avg_ks, _ = evaluate_distributions(real_data, fake_data)
    
    assert avg_ks > 0.99

def test_evaluate_correlations_identical():
    real_data = np.random.randn(500, 3)
    fake_data = real_data.copy()
    
    error = evaluate_correlations(real_data, fake_data)
    
    assert np.isclose(error, 0.0)

def test_evaluate_correlations_inverted():
    x = np.random.randn(500)
    
    real_data = np.column_stack((x, x)) 
    fake_data = np.column_stack((x, -x))
    
    error = evaluate_correlations(real_data, fake_data)
    
    # Matrice Corr Real = [[ 1,  1], 
    #                      [ 1,  1]]
    # Matrice Corr Fake = [[ 1, -1], 
    #                      [-1,  1]]
    # Absolute difference = [[ 0,  2], 
    #                       [ 2,  0]]
    # Average diff = (0+2+2+0) / 4 = 1.0
    
    assert np.isclose(error, 1.0)