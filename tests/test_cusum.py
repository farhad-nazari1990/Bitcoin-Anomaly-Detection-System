'''
**Purpose**: Unit tests for CUSUM detector.

'''
import pytest
import pandas as pd
import numpy as np
from src.detectors.cusum import CUSUMDetector
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    return config_reader.load_all()

@pytest.fixture
def sample_features_with_shift():
    """Create data with regime shift"""
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=500, freq='1h')
    
    # Create returns with regime shift
    returns = np.concatenate([
        np.random.randn(200) * 0.01,  # Normal regime
        np.random.randn(100) * 0.01 + 0.02,  # Upward shift
        np.random.randn(200) * 0.01  # Back to normal
    ])
    
    df = pd.DataFrame({'return_1h': returns}, index=dates)
    return df

def test_cusum_detection(config, sample_features_with_shift):
    """Test CUSUM change point detection"""
    detector = CUSUMDetector(config)
    
    pos, neg, flags = detector.cusum_detection(sample_features_with_shift['return_1h'])
    
    assert len(pos) == len(sample_features_with_shift)
    assert len(neg) == len(sample_features_with_shift)
    assert len(flags) == len(sample_features_with_shift)

def test_detect(config, sample_features_with_shift):
    """Test full detection"""
    detector = CUSUMDetector(config)
    result = detector.detect(sample_features_with_shift)
    
    assert 'cusum_score' in result.columns
    assert 'cusum_flag' in result.columns
    assert 'regime_shift_type' in result.columns

def test_regime_shift_detection(config, sample_features_with_shift):
    """Test that regime shifts are detected"""
    detector = CUSUMDetector(config)
    result = detector.detect(sample_features_with_shift)
    
    # Should detect the regime shift around index 200
    shift_region = result.iloc[180:220]
    assert shift_region['cusum_flag'].sum() > 0