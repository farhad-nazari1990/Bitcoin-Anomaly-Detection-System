'''
**Purpose**: Engineer comprehensive features for anomaly detection.

**Inputs**: Processed data from `data/processed/`

**Outputs**: Feature sets saved to `data/features/`

**Assumptions**:
- Computes returns, volatility, volume metrics
- Uses parameters from params.yaml
- All features are aligned to same timeline

'''
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict
from src.data.loaders import data_loader
from src.pipeline.config_reader import config_reader
from src.utils.logger import logger

class FeatureBuilder:
    """Build features for anomaly detection"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.params = config['params']['features']
        self.output_dir = Path("data/features")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def compute_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute returns at multiple horizons"""
        df = df.copy()
        
        for period in self.params['return_periods']:
            df[f'return_{period}h'] = df['close'].pct_change(period)
            df[f'log_return_{period}h'] = np.log(df['close'] / df['close'].shift(period))
        
        return df
    
    def compute_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute rolling volatility metrics"""
        df = df.copy()
        window = self.params['volatility_window']
        
        # Simple volatility (std of returns)
        df['volatility'] = df['return_1h'].rolling(window).std()
        
        # Parkinson volatility (high-low)
        if all(col in df.columns for col in ['high', 'low']):
            hl_ratio = np.log(df['high'] / df['low'])
            df['parkinson_vol'] = hl_ratio.rolling(window).std() * np.sqrt(1 / (4 * np.log(2)))
        
        # Exponential weighted volatility
        df['ewm_volatility'] = df['return_1h'].ewm(span=window).std()
        
        return df
    
    def compute_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute volume-based features"""
        if 'volume' not in df.columns:
            return df
            
        df = df.copy()
        window = self.params['volume_window']
        
        # Volume statistics
        df['volume_ma'] = df['volume'].rolling(window).mean()
        df['volume_std'] = df['volume'].rolling(window).std()
        df['volume_zscore'] = (df['volume'] - df['volume_ma']) / (df['volume_std'] + 1e-8)
        
        # Volume delta
        df['volume_delta'] = df['volume'].diff()
        df['volume_pct_change'] = df['volume'].pct_change()
        
        # Volume-price metrics
        df['volume_price_corr'] = df['volume'].rolling(window).corr(df['close'])
        
        return df
    
    def compute_mad(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute Median Absolute Deviation"""
        df = df.copy()
        window = self.params['mad_window']
        
        def rolling_mad(series, window):
            """Calculate rolling MAD"""
            return series.rolling(window).apply(
                lambda x: np.median(np.abs(x - np.median(x))),
                raw=True
            )
        
        # MAD for returns
        df['return_mad'] = rolling_mad(df['return_1h'], window)
        
        # MAD for prices
        df['price_mad'] = rolling_mad(df['close'], window)
        
        # MAD z-score
        median_return = df['return_1h'].rolling(window).median()
        df['mad_zscore'] = np.abs(df['return_1h'] - median_return) / (df['return_mad'] + 1e-8)
        
        return df
    
    def compute_bollinger(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute Bollinger Bands features"""
        df = df.copy()
        
        # Use params from config (will be used by detector too)
        window = 20  # Standard Bollinger window
        num_std = 2.0
        
        # Bollinger bands on close price
        df['bb_ma'] = df['close'].rolling(window).mean()
        df['bb_std'] = df['close'].rolling(window).std()
        df['bb_upper'] = df['bb_ma'] + num_std * df['bb_std']
        df['bb_lower'] = df['bb_ma'] - num_std * df['bb_std']
        df['bb_width'] = df['bb_upper'] - df['bb_lower']
        df['bb_zscore'] = (df['close'] - df['bb_ma']) / (df['bb_std'] + 1e-8)
        
        # Bollinger position (0-1)
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_width'] + 1e-8)
        
        return df
    
    def compute_price_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute momentum indicators"""
        df = df.copy()
        
        # Rate of change
        df['roc_12h'] = ((df['close'] - df['close'].shift(12)) / df['close'].shift(12)) * 100
        df['roc_24h'] = ((df['close'] - df['close'].shift(24)) / df['close'].shift(24)) * 100
        
        # Moving average convergence
        df['ema_12'] = df['close'].ewm(span=12).mean()
        df['ema_26'] = df['close'].ewm(span=26).mean()
        df['macd'] = df['ema_12'] - df['ema_26']
        
        return df
    
    def compute_microstructure(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute microstructure features"""
        df = df.copy()
        
        # Bid-ask proxy (high-low spread)
        if all(col in df.columns for col in ['high', 'low', 'close']):
            df['spread_proxy'] = (df['high'] - df['low']) / df['close']
            df['spread_ma'] = df['spread_proxy'].rolling(24).mean()
            df['spread_vol'] = df['spread_proxy'].rolling(24).std()
        
        # Amihud illiquidity (price impact per volume)
        if 'volume' in df.columns:
            df['illiquidity'] = np.abs(df['return_1h']) / (df['volume'] + 1e-8)
            df['illiquidity_ma'] = df['illiquidity'].rolling(24).mean()
        
        return df
    
    def build_features(self, symbol: str) -> pd.DataFrame:
        """
        Build complete feature set for a symbol.
        
        Args:
            symbol: Symbol name
            
        Returns:
            DataFrame with all features
        """
        logger.info(f"Building features for {symbol}")
        
        # Load processed data
        df = data_loader.load_processed(symbol)
        
        # Compute all feature groups
        df = self.compute_returns(df)
        df = self.compute_volatility(df)
        df = self.compute_volume_features(df)
        df = self.compute_mad(df)
        df = self.compute_bollinger(df)
        df = self.compute_price_momentum(df)
        df = self.compute_microstructure(df)
        
        # Drop initial NaN rows
        df = df.dropna()
        
        logger.info(f"Built {df.shape[1]} features, {len(df)} samples")
        
        # Save features
        output_path = self.output_dir / f"{symbol}_features.csv"
        df.to_csv(output_path)
        logger.info(f"Saved features: {output_path}")
        
        return df
    
    def build_all(self) -> Dict[str, pd.DataFrame]:
        """Build features for all symbols"""
        results = {}
        
        for symbol_data in data_loader.load_all_processed().keys():
            features = self.build_features(symbol_data)
            results[symbol_data] = features
        
        return results

def main():
    """Main execution"""
    config = config_reader.load_all()
    builder = FeatureBuilder(config)
    builder.build_all()
    logger.info("Feature building complete")

if __name__ == "__main__":
    main()