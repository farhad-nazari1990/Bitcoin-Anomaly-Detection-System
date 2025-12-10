'''
**Purpose**: Baseline real-time detector using rolling Median Absolute Deviation.

**Inputs**: Feature data

**Outputs**: MAD-based anomaly scores

**Assumptions**:
- Uses MAD as robust alternative to standard deviation
- Threshold from params.yaml
- Real-time friendly (only uses past data)

'''
import pandas as pd
import numpy as np
from typing import Tuple
from src.data.loaders import data_loader
from src.pipeline.config_reader import config_reader
from src.utils.logger import logger

class RollingMADDetector:
    """Rolling Median Absolute Deviation detector"""
    
    def __init__(self, config: dict):
        self.config = config
        self.params = config['params']['rolling_mad']
        
    def compute_mad(self, series: pd.Series, window: int) -> pd.Series:
        """
        Compute rolling MAD.
        
        Args:
            series: Input time series
            window: Rolling window size
            
        Returns:
            Rolling MAD series
        """
        def mad_func(x):
            if len(x) < 2:
                return np.nan
            median = np.median(x)
            return np.median(np.abs(x - median))
        
        return series.rolling(
            window=window,
            min_periods=self.params['min_periods']
        ).apply(mad_func, raw=True)
    
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect anomalies using MAD.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            DataFrame with MAD scores and flags
        """
        logger.info("Running Rolling MAD detector")
        
        window = self.params['window']
        threshold_mult = self.params['threshold_multiplier']
        
        result = pd.DataFrame(index=df.index)
        
        # Compute MAD for returns
        if 'return_1h' in df.columns:
            returns = df['return_1h']
            
            # Rolling median
            rolling_median = returns.rolling(window, min_periods=self.params['min_periods']).median()
            
            # Rolling MAD
            rolling_mad = self.compute_mad(returns, window)
            
            # Deviation from median in MAD units
            deviation = np.abs(returns - rolling_median) / (rolling_mad + 1e-8)
            
            # Anomaly score (normalize to [0, 1])
            max_dev = 10.0  # Cap at 10 MADs
            result['rolling_mad_score'] = np.clip(deviation / max_dev, 0, 1)
            
            # Binary flag
            result['rolling_mad_flag'] = (deviation > threshold_mult).astype(int)
            
            # Store intermediate values for analysis
            result['mad_deviation'] = deviation
            result['rolling_mad'] = rolling_mad
            
        else:
            logger.warning("return_1h not found, MAD detector cannot run")
            result['rolling_mad_score'] = 0.0
            result['rolling_mad_flag'] = 0
        
        logger.info(f"MAD detector found {result['rolling_mad_flag'].sum()} anomalies")
        return result

def main():
    """Main execution for testing"""
    config = config_reader.load_all()
    detector = RollingMADDetector(config)
    
    # Test on first available symbol
    features = data_loader.load_all_features()
    if features:
        symbol = list(features.keys())[0]
        df = features[symbol]
        
        result = detector.detect(df)
        print(result.describe())

if __name__ == "__main__":
    main()