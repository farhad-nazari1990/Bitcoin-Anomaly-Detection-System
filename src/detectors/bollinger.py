'''
**Purpose**: Classical Bollinger Bands Z-score detector.

**Inputs**: Feature data with price information

**Outputs**: Bollinger-based anomaly scores

**Assumptions**:
- Uses standard 20-period, 2-std Bollinger Bands
- Z-score threshold from params.yaml
- Detects price breakouts

'''
import pandas as pd
import numpy as np
from typing import Tuple
from src.data.loaders import data_loader
from src.pipeline.config_reader import config_reader
from src.utils.logger import logger

class BollingerDetector:
    """Bollinger Bands anomaly detector"""
    
    def __init__(self, config: dict):
        self.config = config
        self.params = config['params']['bollinger']
        
    def compute_bollinger_bands(self, prices: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """
        Compute Bollinger Bands.
        
        Args:
            prices: Price series
            
        Returns:
            Tuple of (middle_band, upper_band, lower_band, bandwidth)
        """
        window = self.params['window']
        num_std = self.params['num_std']
        
        # Middle band (SMA)
        middle_band = prices.rolling(window).mean()
        
        # Standard deviation
        std = prices.rolling(window).std()
        
        # Upper and lower bands
        upper_band = middle_band + num_std * std
        lower_band = middle_band - num_std * std
        
        # Bandwidth
        bandwidth = upper_band - lower_band
        
        return middle_band, upper_band, lower_band, bandwidth
    
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect anomalies using Bollinger Bands.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            DataFrame with Bollinger scores and flags
        """
        logger.info("Running Bollinger detector")
        
        result = pd.DataFrame(index=df.index)
        
        if 'close' not in df.columns:
            logger.warning("close price not found, Bollinger detector cannot run")
            result['bollinger_score'] = 0.0
            result['bollinger_flag'] = 0
            return result
        
        # Compute Bollinger Bands
        middle, upper, lower, bandwidth = self.compute_bollinger_bands(df['close'])
        
        # Z-score (distance from middle band in standard deviations)
        std = bandwidth / (2 * self.params['num_std'])
        zscore = np.abs(df['close'] - middle) / (std + 1e-8)
        
        # Anomaly score (normalize to [0, 1])
        max_zscore = 5.0  # Cap at 5 standard deviations
        result['bollinger_score'] = np.clip(zscore / max_zscore, 0, 1)
        
        # Binary flag (beyond Bollinger bands)
        beyond_bands = (df['close'] > upper) | (df['close'] < lower)
        extreme_zscore = zscore > self.params['zscore_threshold']
        result['bollinger_flag'] = (beyond_bands & extreme_zscore).astype(int)
        
        # Store band information
        result['bb_middle'] = middle
        result['bb_upper'] = upper
        result['bb_lower'] = lower
        result['bb_zscore'] = zscore
        
        # Detect squeeze (low volatility period)
        bb_width_ma = bandwidth.rolling(20).mean()
        result['bb_squeeze'] = (bandwidth < bb_width_ma * 0.75).astype(int)
        
        logger.info(f"Bollinger detector found {result['bollinger_flag'].sum()} anomalies")
        return result

def main():
    """Main execution for testing"""
    config = config_reader.load_all()
    detector = BollingerDetector(config)
    
    # Test on first available symbol
    features = data_loader.load_all_features()
    if features:
        symbol = list(features.keys())[0]
        df = features[symbol]
        
        result = detector.detect(df)
        print(result.describe())

if __name__ == "__main__":
    main()