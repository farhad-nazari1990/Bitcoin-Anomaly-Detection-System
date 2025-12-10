'''
**Purpose**: Fetch raw market data for all symbols from various sources.

**Outputs**: Raw OHLCV data saved to `data/raw/{symbol}.csv`

**Assumptions**: 
- Uses yfinance for data fetching
- Fetches hourly data by default
- Lookback period from params.yaml
'''

import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List
from src.pipeline.config_reader import config_reader
from src.utils.logger import logger
from src.utils.time_utils import get_lookback_date

class DataFetcher:
    """Fetch market data for multiple symbols"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.params = config['params']
        self.symbols = config['symbols']['symbols']
        self.output_dir = Path("data/raw")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def fetch_symbol(self, symbol_config: Dict) -> pd.DataFrame:
        """
        Fetch data for a single symbol.
        
        Args:
            symbol_config: Symbol configuration from symbols.yaml
            
        Returns:
            DataFrame with OHLCV data
        """
        symbol = symbol_config['symbol']
        ticker = symbol_config['ticker']
        
        logger.info(f"Fetching data for {symbol} ({ticker})")
        
        # Calculate date range
        lookback = self.params['data']['lookback_days']
        end_date = datetime.now()
        start_date = get_lookback_date(lookback)
        
        try:
            # Fetch data
            data = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                interval='1h',
                progress=False
            )
            
            if data.empty:
                logger.warning(f"No data fetched for {symbol}")
                return pd.DataFrame()
            
            # Standardize column names
            data.columns = data.columns.str.lower()
            
            # Add metadata
            data['symbol'] = symbol
            data['asset_type'] = symbol_config['type']
            
            logger.info(f"Fetched {len(data)} records for {symbol}")
            return data
            
        except Exception as e:
            logger.error(f"Error fetching {symbol}: {e}")
            return pd.DataFrame()
    
    def fetch_all(self) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for all configured symbols.
        
        Returns:
            Dictionary mapping symbol to DataFrame
        """
        results = {}
        
        for symbol_config in self.symbols:
            symbol = symbol_config['symbol']
            df = self.fetch_symbol(symbol_config)
            
            if not df.empty:
                # Save raw data
                output_path = self.output_dir / f"{symbol}.csv"
                df.to_csv(output_path)
                logger.info(f"Saved raw data: {output_path}")
                results[symbol] = df
        
        return results

def main():
    """Main execution"""
    config = config_reader.load_all()
    fetcher = DataFetcher(config)
    fetcher.fetch_all()
    logger.info("Data fetching complete")

if __name__ == "__main__":
    main()