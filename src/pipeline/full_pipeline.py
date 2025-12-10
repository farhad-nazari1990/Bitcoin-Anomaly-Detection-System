'''
**Purpose**: Complete pipeline orchestration for single symbol.

**Inputs**: Symbol name

**Outputs**: Complete analysis results

**Flow**: Data → Features → Detectors → Fusion → Classification → Visualization

'''
import pandas as pd
from pathlib import Path
from typing import Dict
from src.data.loaders import data_loader
from src.features.build_features import FeatureBuilder
from src.detectors.isolation_forest import IsolationForestDetector
from src.detectors.rolling_mad import RollingMADDetector
from src.detectors.bollinger import BollingerDetector
from src.detectors.cusum import CUSUMDetector
from src.detectors.score_fusion import ScoreFusion
from src.classification.classifier import AnomalyClassifier
from src.visualization.plots import AnomalyVisualizer
from src.utils.logger import logger

class AnomalyDetectionPipeline:
    """Complete anomaly detection pipeline"""
    
    def __init__(self, config: dict):
        self.config = config
        self.output_dir = Path("reports/anomalies")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.feature_builder = FeatureBuilder(config)
        self.if_detector = IsolationForestDetector(config)
        self.mad_detector = RollingMADDetector(config)
        self.bb_detector = BollingerDetector(config)
        self.cusum_detector = CUSUMDetector(config)
        self.fusion = ScoreFusion(config)
        self.classifier = AnomalyClassifier(config)
        self.visualizer = AnomalyVisualizer(config)
    
    def run_symbol(self, symbol: str, asset_type: str) -> pd.DataFrame:
        """
        Run complete pipeline for a single symbol.
        
        Args:
            symbol: Symbol name
            asset_type: 'crypto' or 'forex'
            
        Returns:
            Complete results DataFrame
        """
        logger.info(f"=" * 80)
        logger.info(f"Running pipeline for {symbol} ({asset_type})")
        logger.info(f"=" * 80)
        
        try:
            # Load features
            logger.info("Step 1: Loading features")
            features = data_loader.load_features(symbol)
            logger.info(f"Loaded features: {features.shape}")
            
            # Run detectors
            logger.info("Step 2: Running anomaly detectors")
            
            logger.info("  - Isolation Forest")
            if_results = self.if_detector.fit_predict(features)
            
            logger.info("  - Rolling MAD")
            mad_results = self.mad_detector.detect(features)
            
            logger.info("  - Bollinger Bands")
            bb_results = self.bb_detector.detect(features)
            
            logger.info("  - CUSUM")
            cusum_results = self.cusum_detector.detect(features)
            
            # Fuse scores
            logger.info("Step 3: Fusing detector scores")
            detector_results = {
                'isolation_forest': if_results,
                'rolling_mad': mad_results,
                'bollinger': bb_results,
                'cusum': cusum_results
            }
            fused_results = self.fusion.fuse_scores(detector_results)
            
            # Classify anomalies
            logger.info("Step 4: Classifying anomalies")
            classified_results = self.classifier.classify_anomalies(
                fused_results, features, asset_type
            )
            
            # Generate visualizations
            logger.info("Step 5: Generating visualizations")
            self.visualizer.generate_all_plots(classified_results, features, symbol)
            
            # Save results
            logger.info("Step 6: Saving results")
            output_path = self.output_dir / f"{symbol}_anomalies.csv"
            classified_results.to_csv(output_path)
            logger.info(f"Saved results: {output_path}")
            
            # Generate summary report
            self.generate_summary(symbol, classified_results, features)
            
            logger.info(f"Pipeline complete for {symbol}")
            return classified_results
            
        except Exception as e:
            logger.error(f"Error processing {symbol}: {e}", exc_info=True)
            raise
    
    def generate_summary(self, symbol: str, results: pd.DataFrame, features: pd.DataFrame) -> None:
        """
        Generate text summary report.
        
        Args:
            symbol: Symbol name
            results: Pipeline results
            features: Original features
        """
        summary_path = self.output_dir / f"{symbol}_summary.txt"
        
        with open(summary_path, 'w') as f:
            f.write(f"{'='*80}\n")
            f.write(f"ANOMALY DETECTION SUMMARY: {symbol}\n")
            f.write(f"{'='*80}\n\n")
            
            # Overview
            f.write(f"Analysis Period: {features.index[0]} to {features.index[-1]}\n")
            f.write(f"Total Observations: {len(features)}\n")
            f.write(f"Total Anomalies Detected: {results['composite_flag'].sum()}\n")
            f.write(f"Anomaly Rate: {results['composite_flag'].mean()*100:.2f}%\n\n")
            
            # Detector breakdown
            f.write("DETECTOR BREAKDOWN:\n")
            f.write("-" * 40 + "\n")
            detector_flags = [c for c in results.columns if c.endswith('_flag') and 
                            'composite' not in c and 'vote' not in c and 'class' not in c]
            for flag_col in detector_flags:
                detector_name = flag_col.replace('_flag', '').replace('_', ' ').title()
                count = results[flag_col].sum()
                rate = results[flag_col].mean() * 100
                f.write(f"{detector_name:20s}: {count:6d} ({rate:5.2f}%)\n")
            
            f.write("\n")
            
            # Classification breakdown
            if 'classification' in results.columns:
                f.write("ANOMALY CLASSIFICATION:\n")
                f.write("-" * 40 + "\n")
                class_counts = results[results['classification'] != 'normal']['classification'].value_counts()
                for class_name, count in class_counts.items():
                    f.write(f"{class_name:20s}: {count:6d}\n")
                
                f.write("\n")
            
            # Score statistics
            f.write("ANOMALY SCORE STATISTICS:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Mean Composite Score: {results['composite_score'].mean():.4f}\n")
            f.write(f"Max Composite Score:  {results['composite_score'].max():.4f}\n")
            f.write(f"95th Percentile:      {results['composite_score'].quantile(0.95):.4f}\n\n")
            
            # Top anomalies
            f.write("TOP 10 ANOMALIES:\n")
            f.write("-" * 40 + "\n")
            top_anomalies = results.nlargest(10, 'composite_score')
            for idx, row in top_anomalies.iterrows():
                f.write(f"{idx}: Score={row['composite_score']:.4f}, "
                       f"Class={row.get('classification', 'N/A')}\n")
        
        logger.info(f"Saved summary report: {summary_path}")

def main():
    """Main execution for testing"""
    from src.pipeline.config_reader import config_reader
    
    config = config_reader.load_all()
    pipeline = AnomalyDetectionPipeline(config)
    
    # Test on first symbol
    symbols = config['symbols']['symbols']
    if symbols:
        symbol_config = symbols[0]
        pipeline.run_symbol(symbol_config['symbol'], symbol_config['type'])

if __name__ == "__main__":
    main()