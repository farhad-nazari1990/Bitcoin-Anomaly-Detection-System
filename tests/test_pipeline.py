'''
**Purpose**: Integration tests for full pipeline.

'''
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from src.pipeline.full_pipeline import AnomalyDetectionPipeline
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    return config_reader.load_all()

@pytest.fixture
def setup_test_data(tmp_path):
    """Create test data files"""
    # Create directories
    (tmp_path / "data" / "features").mkdir(parents=True, exist_ok=True)
    
    # Generate sample features
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=500, freq='1h')
    
    features = pd.DataFrame({
        'close': 100 + np.cumsum(np.random.randn(500) * 0.5),
        'high': 101 + np.cumsum(np.random.randn(500) * 0.5),
        'low': 99 + np.cumsum(np.random.randn(500) * 0.5),
        'volume': np.random.randint(1000, 10000, 500),
        'return_1h': np.random.randn(500) * 0.02,
        'return_4h': np.random.randn(500) * 0.04,
        'volatility': np.abs(np.random.randn(500) * 0.01),
        'volume_zscore': np.random.randn(500),
        'volume_ma': np.random.randint(5000, 8000, 500),
        'mad_zscore': np.abs(np.random.randn(500)),
        'bb_zscore': np.random.randn(500),
        'bb_position': np.random.rand(500),
        'roc_12h': np.random.randn(500) * 2,
        'spread_proxy': np.random.rand(500) * 0.01,
        'illiquidity': np.random.rand(500) * 0.0001,
        'illiquidity_ma': np.random.rand(500) * 0.0001
    }, index=dates)
    
    # Save test features
    features.to_csv(tmp_path / "data" / "features" / "TEST_features.csv")
    
    return tmp_path

def test_pipeline_initialization(config):
    """Test pipeline can be initialized"""
    pipeline = AnomalyDetectionPipeline(config)
    assert pipeline is not None

def test_pipeline_summary_generation(config, setup_test_data, monkeypatch):
    """Test summary generation"""
    # Change working directory for this test
    monkeypatch.chdir(setup_test_data)
    
    pipeline = AnomalyDetectionPipeline(config)
    
    # Create dummy results
    dates = pd.date_range('2024-01-01', periods=100, freq='1h')
    results = pd.DataFrame({
        'composite_score': np.random.rand(100),
        'composite_flag': np.random.randint(0, 2, 100),
        'classification': ['normal'] * 80 + ['volatility_spike'] * 10 + 
                         ['volume_anomaly'] * 5 + ['mixed'] * 5
    }, index=dates)
    
    features = pd.DataFrame({
        'close': 100 + np.cumsum(np.random.randn(100))
    }, index=dates)
    
    # Generate summary
    pipeline.generate_summary('TEST', results, features)
    
    # Check summary file was created
    summary_file = setup_test_data / "reports" / "anomalies" / "TEST_summary.txt"
    assert summary_file.exists()

@pytest.mark.slow
def test_full_pipeline_run(config, setup_test_data, monkeypatch):
    """Test full pipeline execution (slow test)"""
    monkeypatch.chdir(setup_test_data)
    
    pipeline = AnomalyDetectionPipeline(config)
    
    # Run pipeline
    result = pipeline.run_symbol('TEST', 'crypto')
    
    # Check outputs
    assert result is not None
    assert 'composite_score' in result.columns
    assert 'classification' in result.columns