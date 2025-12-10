'''
**Purpose**: Main entry point - runs complete pipeline for all symbols.

**Execution**: `python src/pipeline/run_all.py`

'''
import time
from pathlib import Path
from src.pipeline.config_reader import config_reader
from src.pipeline.full_pipeline import AnomalyDetectionPipeline
from src.data.fetch_data import DataFetcher
from src.data.preprocess import DataPreprocessor
from src.features.build_features import FeatureBuilder
from src.utils.logger import setup_logger, logger

def main():
    """Main pipeline execution"""
    
    start_time = time.time()
    
    logger.info("="*80)

def generate_cross_symbol_summary(results: dict, config: dict) -> None:
    """
    Generate summary comparing all symbols.
    
    Args:
        results: Dictionary of results per symbol
        config: Configuration dictionary
    """
    import pandas as pd
    
    summary_path = Path("reports/cross_symbol_summary.txt")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(summary_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("CROSS-SYMBOL ANOMALY DETECTION SUMMARY\n")
        f.write("="*80 + "\n\n")
        
        # Comparison table
        f.write("SYMBOL COMPARISON:\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Symbol':<15} {'Total Obs':<12} {'Anomalies':<12} {'Rate %':<10} {'Avg Score':<12}\n")
        f.write("-"*80 + "\n")
        
        for symbol, df in results.items():
            total = len(df)
            anomalies = df['composite_flag'].sum()
            rate = df['composite_flag'].mean() * 100
            avg_score = df['composite_score'].mean()
            f.write(f"{symbol:<15} {total:<12} {anomalies:<12} {rate:<10.2f} {avg_score:<12.4f}\n")
        
        f.write("\n")
        
        # Classification breakdown by symbol
        f.write("CLASSIFICATION BREAKDOWN BY SYMBOL:\n")
        f.write("-"*80 + "\n")
        
        for symbol, df in results.items():
            f.write(f"\n{symbol}:\n")
            if 'classification' in df.columns:
                class_counts = df[df['classification'] != 'normal']['classification'].value_counts()
                for class_name, count in class_counts.items():
                    f.write(f"  {class_name:<25s}: {count:6d}\n")
    
    logger.info(f"Saved cross-symbol summary: {summary_path}")

if __name__ == "__main__":
    main()