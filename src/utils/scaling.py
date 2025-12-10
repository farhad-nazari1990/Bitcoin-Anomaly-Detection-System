import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple

class RobustScaler:
    """Robust scaling using median and IQR"""
    
    def __init__(self):
        self.median_ = None
        self.iqr_ = None
        
    def fit(self, X: np.ndarray) -> 'RobustScaler':
        """Fit scaler to data"""
        self.median_ = np.median(X, axis=0)
        q75 = np.percentile(X, 75, axis=0)
        q25 = np.percentile(X, 25, axis=0)
        self.iqr_ = q75 - q25
        return self
        
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform data"""
        return (X - self.median_) / (self.iqr_ + 1e-8)
        
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit and transform"""
        self.fit(X)
        return self.transform(X)

def scale_features(df: pd.DataFrame, method: str = 'standard') -> Tuple[pd.DataFrame, object]:
    """
    Scale features for anomaly detection.
    
    Args:
        df: DataFrame with features
        method: 'standard' or 'robust'
        
    Returns:
        Scaled DataFrame and fitted scaler
    """
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'robust':
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    scaled_data = scaler.fit_transform(df.values)
    scaled_df = pd.DataFrame(
        scaled_data,
        index=df.index,
        columns=df.columns
    )
    
    return scaled_df, scaler