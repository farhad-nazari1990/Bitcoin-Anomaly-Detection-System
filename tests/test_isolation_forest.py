'''
**Purpose**: Unit tests for Isolation Forest detector.

'''
import pytest
import pandas as pd
import numpy as np
from src.detectors.isolation_forest import IsolationForestDetector
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    """Load test configuration"""
    return config_reader.load_all()

@pytest.fixture
def sample_features():
    """Create sample feature data"""
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=1000, freq='1h')
    
    df = pd.DataFrame({
        'close': 100 + np.cumsum(np.random.randn(1000) * 0.5),
        'return_1h': np.random.randn(1000) * 0.02,
        'return_4h': np.random.randn(1000) * 0.04,
        'volatility': np.abs(np.random.randn(1000) * 0.01),
        'volume_zscore': np.random.randn(1000),
        'mad_zscore': np.abs(np.random.randn(1000)),
        'bb_zscore': np.random.randn(1000),
        'bb_position': np.random.rand(1000)
    }, index=dates)
    
    # Add some anomalies
    anomaly_indices = np.random.choice(1000, 50, replace=False)
    df.loc[df.index[anomaly_indices], 'return_1h'] = np.random.randn(50) * 0.10
    
    return df

def test_detector_initialization(config):
    """Test detector can be initialized"""
    detector = IsolationForestDetector(config)
    assert detector is not None
    assert detector.model is None  # Not fitted yet

def test_feature_selection(config, sample_features):
    """Test feature selection"""
    detector = IsolationForestDetector(config)
    features = detector.select_features(sample_features)
    
    assert len(features) > 0
    assert all(f in sample_features.columns for f in features)

def test_fit(config, sample_features):
    """Test model fitting"""
    detector = IsolationForestDetector(config)
    detector.fit(sample_features)
    
    assert detector.model is not None
    assert detector.scaler is not None
    assert detector.feature_cols is not None

def test_predict(config, sample_features):
    """Test prediction"""
    detector = IsolationForestDetector(config)
    detector.fit(sample_features)
    
    scores, flags = detector.predict(sample_features)
    
    assert len(scores) == len(sample_features)
    assert len(flags) == len(sample_features)
    assert all(0 <= s <= 1 for s in scores)
    assert all(f in [0, 1] for f in flags)

def test_fit_predict(config, sample_features):
    """Test combined fit and predict"""
    detector = IsolationForestDetector(config)
    result = detector.fit_predict(sample_features)
    
    assert 'isolation_forest_score' in result.columns
    assert 'isolation_forest_flag' in result.columns
    assert len(result) == len(sample_features)

def test_anomaly_detection(config, sample_features):
    """Test that anomalies are detected"""
    detector = IsolationForestDetector(config)
    result = detector.fit_predict(sample_features)
    
    # Should detect some anomalies
    assert result['isolation_forest_flag'].sum() > 0
    
    # Scores should vary
    assert result['isolation_forest_score'].std() > 0