'''
**Purpose**: Generate all visualizations for anomaly detection results.

**Outputs**: 
- Timeline charts
- Heatmaps
- Price-volume-volatility comparisons

**Assumptions**:
- Saves plots to `reports/plots/`
- Uses configuration from params.yaml

'''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Optional
from src.utils.logger import logger

class AnomalyVisualizer:
    """Visualize anomaly detection results"""
    
    def __init__(self, config: dict):
        self.config = config
        self.viz_params = config['params']['visualization']
        self.output_dir = Path("reports/plots")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use(self.viz_params['style'])
        sns.set_palette("husl")
        
    def plot_anomaly_timeline(self, df: pd.DataFrame, features: pd.DataFrame, symbol: str) -> None:
        """
        Plot anomaly timeline with price and scores.
        
        Args:
            df: Fused results with anomaly scores
            features: Original features
            symbol: Symbol name
        """
        fig, axes = plt.subplots(4, 1, figsize=self.viz_params['figsize'], sharex=True)
        
        # Plot 1: Price with anomalies
        ax1 = axes[0]
        ax1.plot(features.index, features['close'], label='Close Price', color='blue', alpha=0.7)
        
        # Highlight anomalies
        anomaly_idx = df[df['composite_flag'] == 1].index
        if len(anomaly_idx) > 0:
            ax1.scatter(anomaly_idx, features.loc[anomaly_idx, 'close'], 
                       color='red', s=50, label='Anomaly', zorder=5, alpha=0.7)
        
        ax1.set_ylabel('Price')
        ax1.set_title(f'{symbol} - Anomaly Detection Timeline')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Individual detector scores
        ax2 = axes[1]
        score_cols = [c for c in df.columns if c.endswith('_score') and c != 'composite_score']
        for col in score_cols:
            detector_name = col.replace('_score', '').replace('_', ' ').title()
            ax2.plot(df.index, df[col], label=detector_name, alpha=0.7)
        
        ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Mid Threshold')
        ax2.set_ylabel('Anomaly Score')
        ax2.set_ylim(0, 1)
        ax2.legend(loc='upper right', fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Composite score
        ax3 = axes[2]
        ax3.fill_between(df.index, 0, df['composite_score'], alpha=0.3, color='purple')
        ax3.plot(df.index, df['composite_score'], color='purple', label='Composite Score')
        
        threshold = self.config['params']['fusion']['composite_threshold']
        ax3.axhline(y=threshold, color='red', linestyle='--', label=f'Threshold ({threshold})')
        
        ax3.set_ylabel('Composite Score')
        ax3.set_ylim(0, 1)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Volume
        ax4 = axes[3]
        if 'volume' in features.columns:
            ax4.bar(features.index, features['volume'], alpha=0.5, color='green', label='Volume')
            ax4.set_ylabel('Volume')
            ax4.legend()
        
        ax4.set_xlabel('Date')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        output_path = self.output_dir / f"{symbol}_timeline.png"
        plt.savefig(output_path, dpi=self.viz_params['dpi'], bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved timeline plot: {output_path}")
    
    def plot_anomaly_heatmap(self, df: pd.DataFrame, symbol: str) -> None:
        """
        Plot heatmap of anomaly intensities over time.
        
        Args:
            df: Fused results
            symbol: Symbol name
        """
        # Prepare data for heatmap
        detector_scores = df[[c for c in df.columns if c.endswith('_score')]].copy()
        
        # Resample to daily for better visualization
        daily_scores = detector_scores.resample('D').mean()
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(16, 6))
        
        # Transpose for better layout
        sns.heatmap(daily_scores.T, cmap='YlOrRd', vmin=0, vmax=1, 
                   cbar_kws={'label': 'Anomaly Score'}, ax=ax)
        
        # Clean up labels
        yticks = [label.get_text().replace('_score', '').replace('_', ' ').title() 
                 for label in ax.get_yticklabels()]
        ax.set_yticklabels(yticks, rotation=0)
        
        ax.set_title(f'{symbol} - Anomaly Intensity Heatmap (Daily Aggregation)')
        ax.set_xlabel('Date')
        ax.set_ylabel('Detector')
        
        plt.tight_layout()
        
        # Save
        output_path = self.output_dir / f"{symbol}_heatmap.png"
        plt.savefig(output_path, dpi=self.viz_params['dpi'], bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved heatmap: {output_path}")
    
    def plot_price_volume_volatility(self, df: pd.DataFrame, features: pd.DataFrame, symbol: str) -> None:
        """
        Plot comprehensive price, volume, and volatility comparison.
        
        Args:
            df: Fused results
            features: Original features
            symbol: Symbol name
        """
        fig = plt.figure(figsize=self.viz_params['figsize'])
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # Get anomaly points
        anomalies = df[df['composite_flag'] == 1]
        
        # Plot 1: Price with Bollinger Bands
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(features.index, features['close'], label='Close Price', color='blue')
        
        if 'bb_upper' in df.columns:
            ax1.plot(df.index, df['bb_upper'], 'g--', alpha=0.5, label='BB Upper')
            ax1.plot(df.index, df['bb_lower'], 'g--', alpha=0.5, label='BB Lower')
            ax1.fill_between(df.index, df['bb_lower'], df['bb_upper'], alpha=0.1, color='green')
        
        if len(anomalies) > 0:
            ax1.scatter(anomalies.index, features.loc[anomalies.index, 'close'],
                       color='red', s=100, label='Anomaly', zorder=5, alpha=0.7)
        
        ax1.set_title(f'{symbol} - Price with Anomalies')
        ax1.set_ylabel('Price')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Returns distribution
        ax2 = fig.add_subplot(gs[1, 0])
        if 'return_1h' in features.columns:
            returns = features['return_1h'].dropna()
            ax2.hist(returns, bins=50, alpha=0.7, color='blue', edgecolor='black')
            
            # Mark anomalous returns
            if len(anomalies) > 0:
                anom_returns = features.loc[anomalies.index, 'return_1h'].dropna()
                ax2.hist(anom_returns, bins=20, alpha=0.7, color='red', label='Anomalies')
            
            ax2.set_title('Returns Distribution')
            ax2.set_xlabel('Return')
            ax2.set_ylabel('Frequency')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # Plot 3: Volatility over time
        ax3 = fig.add_subplot(gs[1, 1])
        if 'volatility' in features.columns:
            ax3.plot(features.index, features['volatility'], color='orange', label='Volatility')
            ax3.fill_between(features.index, 0, features['volatility'], alpha=0.3, color='orange')
            
            if len(anomalies) > 0:
                ax3.scatter(anomalies.index, features.loc[anomalies.index, 'volatility'],
                           color='red', s=50, zorder=5, alpha=0.7)
            
            ax3.set_title('Volatility Timeline')
            ax3.set_ylabel('Volatility')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Plot 4: Volume analysis
        ax4 = fig.add_subplot(gs[2, 0])
        if 'volume' in features.columns:
            ax4.bar(features.index, features['volume'], alpha=0.5, color='green', label='Volume')
            
            if 'volume_ma' in features.columns:
                ax4.plot(features.index, features['volume_ma'], color='darkgreen', 
                        linewidth=2, label='Volume MA')
            
            ax4.set_title('Volume Analysis')
            ax4.set_ylabel('Volume')
            ax4.set_xlabel('Date')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        # Plot 5: Classification breakdown
        ax5 = fig.add_subplot(gs[2, 1])
        if 'classification' in df.columns:
            class_counts = df[df['classification'] != 'normal']['classification'].value_counts()
            
            if len(class_counts) > 0:
                colors = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4']
                ax5.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%',
                       colors=colors[:len(class_counts)], startangle=90)
                ax5.set_title('Anomaly Classification Breakdown')
        
        plt.suptitle(f'{symbol} - Comprehensive Analysis', fontsize=16, y=0.995)
        
        # Save
        output_path = self.output_dir / f"{symbol}_comprehensive.png"
        plt.savefig(output_path, dpi=self.viz_params['dpi'], bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved comprehensive plot: {output_path}")
    
    def plot_detector_comparison(self, df: pd.DataFrame, symbol: str) -> None:
        """
        Compare detector performance.
        
        Args:
            df: Fused results
            symbol: Symbol name
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Detector flags comparison
        ax1 = axes[0, 0]
        flag_cols = [c for c in df.columns if c.endswith('_flag') and 'composite' not in c and 'vote' not in c]
        flag_sums = df[flag_cols].sum()
        flag_names = [c.replace('_flag', '').replace('_', ' ').title() for c in flag_cols]
        
        ax1.barh(flag_names, flag_sums.values, color='steelblue')
        ax1.set_xlabel('Number of Anomalies Detected')
        ax1.set_title('Detector Comparison - Total Detections')
        ax1.grid(True, alpha=0.3, axis='x')
        
        # Score distributions
        ax2 = axes[0, 1]
        score_cols = [c for c in df.columns if c.endswith('_score') and c != 'composite_score']
        df[score_cols].boxplot(ax=ax2)
        ax2.set_xticklabels([c.replace('_score', '').replace('_', '\n').title() 
                             for c in score_cols], rotation=0, fontsize=8)
        ax2.set_ylabel('Anomaly Score')
        ax2.set_title('Score Distribution by Detector')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Temporal detection pattern
        ax3 = axes[1, 0]
        daily_flags = df[flag_cols].resample('D').sum()
        daily_flags.plot(ax=ax3, marker='o', markersize=3)
        ax3.set_ylabel('Daily Anomaly Count')
        ax3.set_title('Temporal Detection Pattern')
        ax3.legend([c.replace('_flag', '').replace('_', ' ').title() for c in flag_cols], 
                  fontsize=8, loc='upper left')
        ax3.grid(True, alpha=0.3)
        
        # Correlation heatmap
        ax4 = axes[1, 1]
        score_corr = df[score_cols].corr()
        sns.heatmap(score_corr, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, ax=ax4, cbar_kws={'label': 'Correlation'})
        ax4.set_title('Detector Score Correlation')
        
        plt.suptitle(f'{symbol} - Detector Comparison', fontsize=14)
        plt.tight_layout()
        
        # Save
        output_path = self.output_dir / f"{symbol}_detector_comparison.png"
        plt.savefig(output_path, dpi=self.viz_params['dpi'], bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved detector comparison: {output_path}")
    
    def generate_all_plots(self, df: pd.DataFrame, features: pd.DataFrame, symbol: str) -> None:
        """
        Generate all visualization types.
        
        Args:
            df: Fused results
            features: Original features
            symbol: Symbol name
        """
        logger.info(f"Generating all plots for {symbol}")
        
        self.plot_anomaly_timeline(df, features, symbol)
        self.plot_anomaly_heatmap(df, symbol)
        self.plot_price_volume_volatility(df, features, symbol)
        self.plot_detector_comparison(df, symbol)
        
        logger.info(f"All plots generated for {symbol}")

def main():
    """Main execution for testing"""
    from src.pipeline.config_reader import config_reader
    
    config = config_reader.load_all()
    visualizer = AnomalyVisualizer(config)
    
    logger.info("Visualizer initialized successfully")

if __name__ == "__main__":
    main()