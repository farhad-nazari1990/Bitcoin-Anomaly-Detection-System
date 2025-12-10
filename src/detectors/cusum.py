'''
**Purpose**: CUSUM (Cumulative Sum) detector for regime shifts and shocks.

**Inputs**: Feature data with returns

**Outputs**: CUSUM-based change point detection

**Assumptions**:
- Detects sustained shifts in mean
- Parameters from params.yaml
- Resets after detection (optional)
'''
import pandas as pd
import numpy as np
from typing import Tuple, List
from src.data.loaders import data_loader
from src.pipeline.config_reader import config_reader
from src.utils.logger import logger

class CUSUMDetector:
    """CUSUM change point detector"""
    
    def __init__(self, config: dict):
        self.config = config
        self.params = config['params']['cusum']
        
    def cusum_detection(self, series: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Perform CUSUM detection.
        
        Args:
            series: Input time series
            
        Returns:
            Tuple of (positive_cusum, negative_cusum, binary_flags)
        """
        threshold = self.params['threshold']
        drift = self.params['drift']
        reset = self.params['reset_on_detection']
        
        # Initialize
        n = len(series)
        pos_cusum = np.zeros(n)
        neg_cusum = np.zeros(n)
        flags = np.zeros(n, dtype=int)
        
        # Compute mean for centering
        mean = series.mean()
        centered = series - mean
        
        # CUSUM algorithm
        for i in range(1, n):
            # Positive CUSUM (detects upward shift)
            pos_cusum[i] = max(0, pos_cusum[i-1] + centered.iloc[i] - drift)
            
            # Negative CUSUM (detects downward shift)
            neg_cusum[i] = max(0, neg_cusum[i-1] - centered.iloc[i] - drift)
            
            # Check for detection
            if pos_cusum[i] > threshold or neg_cusum[i] > threshold:
                flags[i] = 1
                
                # Reset if configured
                if reset:
                    pos_cusum[i] = 0
                    neg_cusum[i] = 0
        
        return (
            pd.Series(pos_cusum, index=series.index),
            pd.Series(neg_cusum, index=series.index),
            pd.Series(flags, index=series.index)
        )
    
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect regime shifts using CUSUM.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            DataFrame with CUSUM scores and flags
        """
        logger.info("Running CUSUM detector")
        
        result = pd.DataFrame(index=df.index)
        
        if 'return_1h' not in df.columns:
            logger.warning("return_1h not found, CUSUM detector cannot run")
            result['cusum_score'] = 0.0
            result['cusum_flag'] = 0
            return result
        
        # Run CUSUM on returns
        pos_cusum, neg_cusum, flags = self.cusum_detection(df['return_1h'])
        
        # Combined CUSUM statistic
        combined_cusum = pd.DataFrame({
            'pos': pos_cusum,
            'neg': neg_cusum
        }).max(axis=1)
        
        # Anomaly score (normalize to [0, 1])
        max_cusum = self.params['threshold'] * 2
        result['cusum_score'] = np.clip(combined_cusum / max_cusum, 0, 1)
        
        # Binary flag
        result['cusum_flag'] = flags.astype(int)
        
        # Store CUSUM components
        result['cusum_positive'] = pos_cusum
        result['cusum_negative'] = neg_cusum
        
        # Detect regime type
        result['regime_shift_type'] = 0  # 0: none, 1: upward, -1: downward
        result.loc[flags == 1, 'regime_shift_type'] = np.where(
            pos_cusum[flags == 1] > neg_cusum[flags == 1],
            1,  # upward shift
            -1  # downward shift
        )
        
        logger.info(f"CUSUM detector found {result['cusum_flag'].sum()} change points")
        return result

def main():
    """Main execution for testing"""
    config = config_reader.load_all()
    detector = CUSUMDetector(config)
    
    # Test on first available symbol
    features = data_loader.load_all_features()
    if features:
        symbol = list(features.keys())[0]
        df = features[symbol]
        
        result = detector.detect(df)
        print(result.describe())

if __name__ == "__main__":
    main()