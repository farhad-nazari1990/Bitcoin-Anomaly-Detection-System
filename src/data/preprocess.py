'''

**Purpose**: Clean and preprocess raw data with consistent quality checks.

**Inputs**: Raw CSV files from `data/raw/`

**Outputs**: Cleaned data saved to `data/processed/`

**Assumptions**:
- Handles missing values via forward fill
- Removes outliers beyond 5 standard deviations
- Ensures monotonic datetime index

'''
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict
from src.utils.logger import logger
from src.utils.time_utils import ensure_datetime_index, resample_ohlcv

class DataPreprocessor:
    """Preprocess raw market data"""
    
    def __init__(self):
        self.raw_dir = Path("data/raw")
        self.processed_dir = Path("data/processed")
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
    def clean_ohlcv(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean OHLCV data.
        
        Steps:
        1. Remove duplicates
        2. Handle missing values
        3. Remove extreme outliers
        4. Ensure proper OHLCV relationships
        
        Args:
            df: Raw OHLCV DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        df = df.copy()
        
        # Ensure datetime index
        df = ensure_datetime_index(df)
        
        # Remove duplicates
        df = df[~df.index.duplicated(keep='first')]
        
        # Sort by index
        df = df.sort_index()
        
        # Forward fill missing values (max 3 periods)
        df = df.fillna(method='ffill', limit=3)
        
        # Remove remaining NaN rows
        df = df.dropna()
        
        # Remove extreme outliers (>5 std devs)
        for col in ['open', 'high', 'low', 'close']:
            if col in df.columns:
                mean = df[col].mean()
                std = df[col].std()
                df = df[np.abs(df[col] - mean) < 5 * std]
        
        # Ensure OHLC relationships
        if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
            # High should be max
            df['high'] = df[['open', 'high', 'low', 'close']].max(axis=1)
            # Low should be min
            df['low'] = df[['open', 'high', 'low', 'close']].min(axis=1)
        
        # Ensure positive volume
        if 'volume' in df.columns:
            df['volume'] = df['volume'].clip(lower=0)
        
        logger.info(f"Cleaned data: {len(df)} records")
        return df
    
    def add_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add basic preprocessing features"""
        df = df.copy()
        
        # Typical price
        if all(col in df.columns for col in ['high', 'low', 'close']):
            df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
        
        # Price range
        if all(col in df.columns for col in ['high', 'low']):
            df['price_range'] = df['high'] - df['low']
            df['price_range_pct'] = df['price_range'] / df['close']
        
        # Volume MA (if available)
        if 'volume' in df.columns:
            df['volume_ma_24h'] = df['volume'].rolling(24).mean()
        
        return df
    
    def process_symbol(self, symbol: str) -> pd.DataFrame:
        """
        Process single symbol.
        
        Args:
            symbol: Symbol name
            
        Returns:
            Processed DataFrame
        """
        logger.info(f"Processing {symbol}")
        
        # Load raw data
        raw_path = self.raw_dir / f"{symbol}.csv"
        if not raw_path.exists():
            logger.warning(f"Raw data not found: {raw_path}")
            return pd.DataFrame()
        
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        
        # Clean data
        df = self.clean_ohlcv(df)
        
        # Add basic features
        df = self.add_basic_features(df)
        
        # Save processed data
        output_path = self.processed_dir / f"{symbol}_processed.csv"
        df.to_csv(output_path)
        logger.info(f"Saved processed data: {output_path}")
        
        return df
    
    def process_all(self) -> Dict[str, pd.DataFrame]:
        """Process all symbols"""
        results = {}
        
        for raw_file in self.raw_dir.glob("*.csv"):
            symbol = raw_file.stem
            df = self.process_symbol(symbol)
            if not df.empty:
                results[symbol] = df
        
        logger.info(f"Processed {len(results)} symbols")
        return results

def main():
    """Main execution"""
    preprocessor = DataPreprocessor()
    preprocessor.process_all()
    logger.info("Preprocessing complete")

if __name__ == "__main__":
    main()