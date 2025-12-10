'''
**Purpose**: Unit tests for score fusion.

'''
import pytest
import pandas as pd
import numpy as np
from src.detectors.score_fusion import ScoreFusion
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    return config_reader.load_all()

@pytest.fixture
def sample_detector_results():
    """Create sample detector results"""
    dates = pd.date_range('2024-01-01', periods=100, freq='1h')
    
    results = {
        'isolation_forest': pd.DataFrame({
            'isolation_forest_score': np.random.rand(100),
            'isolation_forest_flag': np.random.randint(0, 2, 100)
        }, index=dates),
        'rolling_mad': pd.DataFrame({
            'rolling_mad_score': np.random.rand(100),
            'rolling_mad_flag': np.random.randint(0, 2, 100)
        }, index=dates),
        'bollinger': pd.DataFrame({
            'bollinger_score': np.random.rand(100),
            'bollinger_flag': np.random.randint(0, 2, 100)
        }, index=dates),
        'cusum': pd.DataFrame({
            'cusum_score': np.random.rand(100),
            'cusum_flag': np.random.randint(0, 2, 100)
        }, index=dates)
    }
    
    return results

def test_fusion_initialization(config):
    """Test fusion initialization"""
    fusion = ScoreFusion(config)
    
    assert fusion.weights is not None
    assert abs(sum(fusion.weights.values()) - 1.0) < 1e-6  # Weights sum to 1

def test_fuse_scores(config, sample_detector_results):
    """Test score fusion"""
    fusion = ScoreFusion(config)
    result = fusion.fuse_scores(sample_detector_results)
    
    assert 'composite_score' in result.columns
    assert 'composite_flag' in result.columns
    assert len(result) == 100

def test_composite_score_range(config, sample_detector_results):
    """Test composite scores are in valid range"""
    fusion = ScoreFusion(config)
    result = fusion.fuse_scores(sample_detector_results)
    
    assert all(0 <= s <= 1 for s in result['composite_score'])

def test_detector_agreement(config, sample_detector_results):
    """Test detector agreement analysis"""
    fusion = ScoreFusion(config)
    result = fusion.fuse_scores(sample_detector_results)
    
    agreement = fusion.get_detector_agreement(result)
    
    # Agreement matrix should be square
    assert agreement.shape[0] == agreement.shape[1]
    
    # Diagonal should be 1.0 (perfect agreement with self)
    assert all(agreement.iloc[i, i] == 1.0 for i in range(len(agreement)))