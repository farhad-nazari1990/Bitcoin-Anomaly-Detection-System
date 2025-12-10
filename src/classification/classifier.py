'''
**Purpose**: Classify anomalies into specific types.

**Inputs**: Fused detector results + features

**Outputs**: Anomaly classifications

**Classifications**:
- High-volatility spike
- Volume anomaly
- Micro-structure irregularity
- Mixed anomaly

'''
import pandas as pd
import numpy as np
from typing import Dict, List
from src.utils.logger import logger

class AnomalyClassifier:
    """Classify detected anomalies into specific types"""
    
    def __init__(self, config: dict):
        self.config = config
        self.class_params = config['params']['classification']
        self.thresholds = config['thresholds']
        
    def classify_volatility_spike(self, df: pd.DataFrame, asset_type: str) -> pd.Series:
        """
        Detect high-volatility spikes.
        
        Args:
            df: DataFrame with features
            asset_type: 'crypto' or 'forex'
            
        Returns:
            Binary series indicating volatility spikes
        """
        threshold = self.thresholds[asset_type]['volatility_high']
        
        # Check absolute returns
        if 'return_1h' in df.columns:
            high_return = np.abs(df['return_1h']) > threshold
        else:
            high_return = pd.Series(False, index=df.index)
        
        # Check volatility metrics
        if 'volatility' in df.columns:
            vol_threshold = df['volatility'].quantile(0.95)
            high_vol = df['volatility'] > vol_threshold
        else:
            high_vol = pd.Series(False, index=df.index)
        
        # Combine conditions
        volatility_spike = high_return | high_vol
        
        return volatility_spike.astype(int)
    
    def classify_volume_anomaly(self, df: pd.DataFrame, asset_type: str) -> pd.Series:
        """
        Detect volume anomalies.
        
        Args:
            df: DataFrame with features
            asset_type: 'crypto' or 'forex'
            
        Returns:
            Binary series indicating volume anomalies
        """
        threshold = self.thresholds[asset_type]['volume_multiplier']
        
        if 'volume_zscore' not in df.columns:
            return pd.Series(0, index=df.index)
        
        # Extreme volume deviation
        volume_anomaly = np.abs(df['volume_zscore']) > threshold
        
        return volume_anomaly.astype(int)
    
    def classify_microstructure(self, df: pd.DataFrame) -> pd.Series:
        """
        Detect microstructure irregularities.
        
        Args:
            df: DataFrame with features
            
        Returns:
            Binary series indicating microstructure anomalies
        """
        microstructure_flags = []
        
        # Abnormal spread
        if 'spread_proxy' in df.columns and 'spread_ma' in df.columns:
            spread_spike = df['spread_proxy'] > 3 * df['spread_ma']
            microstructure_flags.append(spread_spike)
        
        # Illiquidity spike
        if 'illiquidity' in df.columns and 'illiquidity_ma' in df.columns:
            illiq_spike = df['illiquidity'] > 3 * df['illiquidity_ma']
            microstructure_flags.append(illiq_spike)
        
        # Combine microstructure signals
        if microstructure_flags:
            microstructure = pd.concat(microstructure_flags, axis=1).any(axis=1)
        else:
            microstructure = pd.Series(False, index=df.index)
        
        return microstructure.astype(int)
    
    def classify_anomalies(self, fused_results: pd.DataFrame, features: pd.DataFrame, asset_type: str) -> pd.DataFrame:
        """
        Classify all detected anomalies.
        
        Args:
            fused_results: Fused detector results
            features: Original features DataFrame
            asset_type: 'crypto' or 'forex'
            
        Returns:
            DataFrame with classification columns
        """
        logger.info(f"Classifying anomalies for {asset_type}")
        
        result = fused_results.copy()
        
        # Only classify where anomaly is detected
        anomaly_mask = result['composite_flag'] == 1
        
        # Initialize classification columns
        result['class_volatility_spike'] = 0
        result['class_volume_anomaly'] = 0
        result['class_microstructure'] = 0
        result['class_mixed'] = 0
        result['classification'] = 'normal'
        
        if anomaly_mask.sum() == 0:
            logger.info("No anomalies to classify")
            return result
        
        # Compute classification flags
        vol_spike = self.classify_volatility_spike(features, asset_type)
        vol_anomaly = self.classify_volume_anomaly(features, asset_type)
        micro_anomaly = self.classify_microstructure(features)
        
        # Apply classifications only to detected anomalies
        result.loc[anomaly_mask, 'class_volatility_spike'] = vol_spike[anomaly_mask]
        result.loc[anomaly_mask, 'class_volume_anomaly'] = vol_anomaly[anomaly_mask]
        result.loc[anomaly_mask, 'class_microstructure'] = micro_anomaly[anomaly_mask]
        
        # Count active classifications
        class_cols = ['class_volatility_spike', 'class_volume_anomaly', 'class_microstructure']
        result['class_count'] = result[class_cols].sum(axis=1)
        
        # Assign primary classification
        result.loc[result['class_count'] > 1, 'class_mixed'] = 1
        result.loc[result['class_count'] > 1, 'classification'] = 'mixed'
        
        result.loc[(result['class_volatility_spike'] == 1) & (result['class_count'] == 1), 'classification'] = 'volatility_spike'
        result.loc[(result['class_volume_anomaly'] == 1) & (result['class_count'] == 1), 'classification'] = 'volume_anomaly'
        result.loc[(result['class_microstructure'] == 1) & (result['class_count'] == 1), 'classification'] = 'microstructure'
        
        # Statistics
        classification_counts = result['classification'].value_counts()
        logger.info(f"Classification breakdown:\n{classification_counts}")
        
        return result

def main():
    """Main execution for testing"""
    from src.pipeline.config_reader import config_reader
    from src.data.loaders import data_loader
    
    config = config_reader.load_all()
    classifier = AnomalyClassifier(config)
    
    # This would normally be called from the pipeline
    logger.info("Classifier initialized successfully")

if __name__ == "__main__":
    main()