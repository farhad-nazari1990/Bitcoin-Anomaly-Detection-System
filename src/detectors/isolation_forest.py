'''
**Purpose**: Main ML-based anomaly detector using Isolation Forest.

**Inputs**: Feature data from `data/features/`

**Outputs**: Anomaly scores and binary flags

**Assumptions**:
- Uses contamination parameter from params.yaml
- Returns anomaly scores in [0, 1] range
- Higher score = more anomalous

'''
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest as SKIsolationForest
from pathlib import Path
from typing import Tuple, List
from src.data.loaders import data_loader
from src.pipeline.config_reader import config_reader
from src.utils.scaling import scale_features
from src.utils.logger import logger

class IsolationForestDetector:
    """Isolation Forest anomaly detector"""
    
    def __init__(self, config: dict):
        self.config = config
        self.params = config['params']['isolation_forest']
        self.model = None
        self.feature_cols = None
        self.scaler = None
        
    def select_features(self, df: pd.DataFrame) -> List[str]:
        """
        Select features for anomaly detection.
        
        Prioritize:
        - Returns at multiple horizons
        - Volatility metrics
        - Volume anomalies
        - Microstructure indicators
        
        Args:
            df: Feature DataFrame
            
        Returns:
            List of selected feature column names
        """
        feature_groups = [
            # Returns
            [c for c in df.columns if 'return_' in c and 'mad' not in c],
            # Volatility
            [c for c in df.columns if 'volatility' in c or 'parkinson' in c],
            # Volume
            ['volume_zscore', 'volume_pct_change'] if 'volume_zscore' in df.columns else [],
            # MAD
            ['mad_zscore'] if 'mad_zscore' in df.columns else [],
            # Bollinger
            ['bb_zscore', 'bb_position'] if 'bb_zscore' in df.columns else [],
            # Momentum
            ['roc_12h', 'roc_24h', 'macd'] if 'macd' in df.columns else [],
            # Microstructure
            ['spread_proxy', 'illiquidity'] if 'spread_proxy' in df.columns else []
        ]
        
        # Flatten and filter
        features = [f for group in feature_groups for f in group if f in df.columns]
        
        # Remove duplicates while preserving order
        features = list(dict.fromkeys(features))
        
        logger.info(f"Selected {len(features)} features for Isolation Forest")
        return features
    
    def fit(self, df: pd.DataFrame) -> 'IsolationForestDetector':
        """
        Fit Isolation Forest model.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            Self for chaining
        """
        # Select features
        self.feature_cols = self.select_features(df)
        X = df[self.feature_cols].copy()
        
        # Handle any remaining NaNs
        X = X.ffill().fillna(0)
        
        # Scale features
        X_scaled, self.scaler = scale_features(X, method='robust')
        
        # Initialize and fit model
        self.model = SKIsolationForest(
            n_estimators=self.params['n_estimators'],
            max_samples=self.params['max_samples'],
            contamination=self.params['contamination'],
            max_features=self.params['max_features'],
            bootstrap=self.params['bootstrap'],
            random_state=self.config['params']['random_state'],
            n_jobs=self.config['params']['n_jobs']
        )
        
        self.model.fit(X_scaled)
        logger.info("Isolation Forest model fitted")
        
        return self
    
    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict anomalies.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            Tuple of (anomaly_scores, binary_flags)
            - anomaly_scores: [0, 1] where 1 is most anomalous
            - binary_flags: 1 for anomaly, 0 for normal
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Prepare features
        X = df[self.feature_cols].copy()
        X = X.ffill().fillna(0)
        
        # Scale
        X_scaled = self.scaler.transform(X.values)
        
        # Predict
        # decision_function returns negative scores (more negative = more anomalous)
        raw_scores = self.model.decision_function(X_scaled)
        
        # Convert to [0, 1] range (higher = more anomalous)
        # Normalize using percentile-based approach
        anomaly_scores = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-8)
        
        # Binary predictions
        predictions = self.model.predict(X_scaled)
        binary_flags = (predictions == -1).astype(int)
        
        return anomaly_scores, binary_flags
    
    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and predict in one step.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            DataFrame with anomaly scores and flags
        """
        self.fit(df)
        scores, flags = self.predict(df)
        
        result = pd.DataFrame({
            'isolation_forest_score': scores,
            'isolation_forest_flag': flags
        }, index=df.index)
        
        return result

def main():
    """Main execution for testing"""
    config = config_reader.load_all()
    detector = IsolationForestDetector(config)
    
    # Test on first available symbol
    features = data_loader.load_all_features()
    if features:
        symbol = list(features.keys())[0]
        df = features[symbol]
        
        result = detector.fit_predict(df)
        logger.info(f"Detected {result['isolation_forest_flag'].sum()} anomalies")
        print(result.describe())

if __name__ == "__main__":
    main()