import pandas as pd
from datetime import datetime, timedelta
from typing import Optional

def get_lookback_date(days: int) -> datetime:
    """Get date N days ago"""
    return datetime.now() - timedelta(days=days)

def resample_ohlcv(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Resample OHLCV data to different frequency.
    
    Args:
        df: DataFrame with OHLCV columns
        freq: Pandas frequency string (e.g., '1h', '1d')
        
    Returns:
        Resampled DataFrame
    """
    resampled = df.resample(freq).agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    })
    return resampled.dropna()

def ensure_datetime_index(df: pd.DataFrame, date_column: Optional[str] = None) -> pd.DataFrame:
    """Ensure DataFrame has datetime index"""
    if date_column:
        df = df.copy()
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.set_index(date_column)
    
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    
    return df