'''

**Purpose**: Unified data loading interface for all pipeline components.

**Outputs**: Standardized DataFrames for downstream processing.

'''
import pandas as pd
from pathlib import Path
from typing import Optional, List
from src.utils.logger import logger

class DataLoader:
    """Load processed and feature data"""
    
    def __init__(self):
        self.processed_dir = Path("data/processed")
        self.features_dir = Path("data/features")
        
    def load_processed(self, symbol: str) -> pd.DataFrame:
        """
        Load processed data for symbol.
        
        Args:
            symbol: Symbol name
            
        Returns:
            Processed DataFrame
        """
        filepath = self.processed_dir / f"{symbol}_processed.csv"
        
        if not filepath.exists():
            raise FileNotFoundError(f"Processed data not found: {filepath}")
        
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        logger.info(f"Loaded processed data for {symbol}: {len(df)} records")
        return df
    
    def load_features(self, symbol: str) -> pd.DataFrame:
        """
        Load feature data for symbol.
        
        Args:
            symbol: Symbol name
            
        Returns:
            Features DataFrame
        """
        filepath = self.features_dir / f"{symbol}_features.csv"
        
        if not filepath.exists():
            raise FileNotFoundError(f"Feature data not found: {filepath}")
        
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        logger.info(f"Loaded features for {symbol}: {df.shape}")
        return df
    
    def load_all_processed(self) -> dict:
        """Load all processed data"""
        results = {}
        for filepath in self.processed_dir.glob("*_processed.csv"):
            symbol = filepath.stem.replace('_processed', '')
            results[symbol] = self.load_processed(symbol)
        return results
    
    def load_all_features(self) -> dict:
        """Load all feature data"""
        results = {}
        for filepath in self.features_dir.glob("*_features.csv"):
            symbol = filepath.stem.replace('_features', '')
            results[symbol] = self.load_features(symbol)
        return results

# Global loader instance
data_loader = DataLoader()