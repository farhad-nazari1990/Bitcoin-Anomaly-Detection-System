'''
**Purpose**: Unit tests for Bollinger detector.

'''
import pytest
import pandas as pd
import numpy as np
from src.detectors.bollinger import BollingerDetector
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    return config_reader.load_all()

@pytest.fixture
def sample_features():
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=500, freq='1h')
    
    # Generate price with trend
    price = 100 + np.cumsum(np.random.randn(500) * 0.5)
    
    # Add price spikes
    price[100] = price[99] * 1.10
    price[200] = price[199] * 0.90
    
    df = pd.DataFrame({'close': price}, index=dates)
    return df

def test_bollinger_computation(config, sample_features):
    """Test Bollinger Bands computation"""
    detector = BollingerDetector(config)
    
    middle, upper, lower, bandwidth = detector.compute_bollinger_bands(sample_features['close'])
    
    assert len(middle) == len(sample_features)
    assert all(upper >= middle)
    assert all(middle >= lower)

def test_detect(config, sample_features):
    """Test detection"""
    detector = BollingerDetector(config)
    result = detector.detect(sample_features)
    
    assert 'bollinger_score' in result.columns
    assert 'bollinger_flag' in result.columns
    assert 'bb_upper' in result.columns
    assert 'bb_lower' in result.columns

def test_breakout_detection(config, sample_features):
    """Test that price breakouts are detected"""
    detector = BollingerDetector(config)
    result = detector.detect(sample_features)
    
    # Should detect some breakouts
    assert result['bollinger_flag'].sum() > 0