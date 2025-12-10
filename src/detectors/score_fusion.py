"""
**Purpose**: Fuse scores from all detectors into a composite anomaly score.

**Inputs**: Individual detector outputs

**Outputs**: Unified composite score

**Assumptions**:
- Weighted average based on params.yaml
- All scores in [0, 1] range
- Higher weight = more trusted detector
"""

import pandas as pd
import numpy as np
from typing import Dict
from src.utils.logger import logger

class ScoreFusion:
    """Fuse multiple anomaly detector scores"""
    
    def __init__(self, config: dict):
        self.config = config
        self.weights = config['params']['fusion']['weights']
        self.threshold = config['params']['fusion']['composite_threshold']
        
        # Normalize weights
        total_weight = sum(self.weights.values())
        self.weights = {k: v/total_weight for k, v in self.weights.items()}
        
        logger.info(f"Score fusion weights: {self.weights}")
    
    def fuse_scores(self, detector_results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Fuse scores from multiple detectors.
        
        Args:
            detector_results: Dictionary mapping detector name to results DataFrame
            
        Returns:
            DataFrame with composite scores and flags
        """
        # Collect all results
        all_dfs = []
        for detector_name, df in detector_results.items():
            all_dfs.append(df)
        
        # Merge all results
        result = pd.concat(all_dfs, axis=1)
        
        # Compute weighted composite score
        composite_score = pd.Series(0.0, index=result.index)
        
        for detector, weight in self.weights.items():
            score_col = f"{detector}_score"
            if score_col in result.columns:
                # Fill NaN with 0 (no anomaly)
                detector_score = result[score_col].fillna(0)
                composite_score += weight * detector_score
            else:
                logger.warning(f"Score column {score_col} not found")
        
        result['composite_score'] = composite_score
        
        # Composite binary flag
        result['composite_flag'] = (composite_score > self.threshold).astype(int)
        
        # Voting-based flag (majority vote)
        flag_cols = [c for c in result.columns if c.endswith('_flag') and c != 'composite_flag']
        if flag_cols:
            result['vote_count'] = result[flag_cols].sum(axis=1)
            result['vote_flag'] = (result['vote_count'] >= len(flag_cols) / 2).astype(int)
        
        # Anomaly intensity (how many detectors agree)
        if flag_cols:
            result['anomaly_intensity'] = result[flag_cols].sum(axis=1) / len(flag_cols)
        
        logger.info(f"Composite score computed: {result['composite_flag'].sum()} anomalies detected")
        
        return result
    
    def get_detector_agreement(self, result: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze detector agreement.
        
        Args:
            result: Fused results DataFrame
            
        Returns:
            Agreement statistics
        """
        flag_cols = [c for c in result.columns if c.endswith('_flag')]
        
        # Pairwise agreement matrix
        agreement = pd.DataFrame(
            index=flag_cols,
            columns=flag_cols,
            dtype=float
        )
        
        for col1 in flag_cols:
            for col2 in flag_cols:
                if col1 == col2:
                    agreement.loc[col1, col2] = 1.0
                else:
                    # Jaccard similarity
                    intersection = (result[col1] & result[col2]).sum()
                    union = (result[col1] | result[col2]).sum()
                    agreement.loc[col1, col2] = intersection / (union + 1e-8)
        
        return agreement

def main():
    """Main execution for testing"""
    from src.pipeline.config_reader import config_reader
    from src.data.loaders import data_loader
    from src.detectors.isolation_forest import IsolationForestDetector
    from src.detectors.rolling_mad import RollingMADDetector
    from src.detectors.bollinger import BollingerDetector
    from src.detectors.cusum import CUSUMDetector
    
    config = config_reader.load_all()
    
    # Load features
    features = data_loader.load_all_features()
    if not features:
        logger.error("No features found")
        return
    
    symbol = list(features.keys())[0]
    df = features[symbol]
    
    # Run all detectors
    if_detector = IsolationForestDetector(config)
    mad_detector = RollingMADDetector(config)
    bb_detector = BollingerDetector(config)
    cusum_detector = CUSUMDetector(config)
    
    results = {
        'isolation_forest': if_detector.fit_predict(df),
        'rolling_mad': mad_detector.detect(df),
        'bollinger': bb_detector.detect(df),
        'cusum': cusum_detector.detect(df)
    }
    
    # Fuse scores
    fusion = ScoreFusion(config)
    fused = fusion.fuse_scores(results)
    
    print(fused[['composite_score', 'composite_flag', 'anomaly_intensity']].describe())

if __name__ == "__main__":
    main()