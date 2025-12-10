'''
**Purpose**: Unit tests for Rolling MAD detector.

'''
import pytest
import pandas as pd
import numpy as np
from src.detectors.rolling_mad import RollingMADDetector
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    return config_reader.load_all()

@pytest.fixture
def sample_features():
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=500, freq='1h')
    
    returns = np.random.randn(500) * 0.01
    # Add anomalies
    returns[100] = 0.10
    returns[200] = -0.08
    returns[300] = 0.12
    
    df = pd.DataFrame({
        'return_1h': returns,
        'close': 100 + np.cumsum(returns)
    }, index=dates)
    
    return df

def test_mad_computation(config, sample_features):
    """Test MAD computation"""
    detector = RollingMADDetector(config)
    
    mad = detector.compute_mad(sample_features['return_1h'], window=24)
    assert len(mad) == len(sample_features)
    assert not mad.isna().all()

def test_detect(config, sample_features):
    """Test anomaly detection"""
    detector = RollingMADDetector(config)
    result = detector.detect(sample_features)
    
    assert 'rolling_mad_score' in result.columns
    assert 'rolling_mad_flag' in result.columns
    assert len(result) == len(sample_features)

def test_anomaly_flagging(config, sample_features):
    """Test that extreme returns are flagged"""
    detector = RollingMADDetector(config)
    result = detector.detect(sample_features)
    
    # Should detect the inserted anomalies
    assert result['rolling_mad_flag'].sum() > 0
    
    # Extreme returns should have high scores
    extreme_idx = sample_features['return_1h'].abs().nlargest(3).index
    assert result.loc[extreme_idx, 'rolling_mad_score'].mean() > 0.5