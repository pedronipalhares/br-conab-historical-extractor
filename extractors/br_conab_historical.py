import pandas as pd
import numpy as np
import warnings
import logging
import sys
from pathlib import Path
import requests
from typing import Dict
import os
import urllib3
import re
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
# Import the utility functions
from import_utils import ensure_datasets_dir, save_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402
OFFLINE_ENABLED = True

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings("ignore")
warnings.simplefilter(action='ignore', category=FutureWarning)

CONAB_WORKBOOKS = 'https://www.gov.br/conab/pt-br/atuacao/informacoes-agropecuarias/safras/series-historicas/graos'
STATES = set('AC AL AM AP BA CE DF ES GO MA MG MS MT PA PB PE PI PR RJ RN RO RR RS SC SE SP TO'.split())
HARVEST = re.compile(r'^((?:19|20)\d{2}(?:/\d{2})?)(?=\s|\.0$|Previs|$)', re.I)
IDENTITY = ['Harvest', 'State', 'Crop', 'Season']
METRICS = ['Area', 'Production', 'Productivity']
WORKBOOKS = {
    'amendoim': ('Peanut', ('amendoim1a', 'amendoim2a')),
    'arroz': ('Rice', ('arroztotal',)),
    'aveia': ('Oats', ('aveia',)),
    'canola': ('Canola', ('canola',)),
    'centeio': ('Rye', ('centeio',)),
    'cevada': ('Barley', ('cevada',)),
    'feijao': ('Beans', ('feijao1a', 'feijao2a', 'feijao3a')),
    'gergelim': ('Sesame', ('gergelim',)),
    'girassol': ('Sunflower', ('girassol',)),
    'mamona': ('Castor Bean', ('mamona',)),
    'milho': ('Corn', ('milho1a', 'milho2a', 'milho3a')),
    'soja': ('Soy', ('soja',)),
    'sorgo': ('Sorghum', ('sorgo',)),
    'trigo': ('Wheat', ('trigo',)),
    'triticale': ('Triticale', ('triticale',)),
}


def _sheet_observations(book, sheet, units):
    raw = book.parse(sheet, header=None)
    if units not in ' '.join(raw.iloc[:5, 0].astype(str)):
        raise ValueError(f'Unexpected CONAB workbook units in {sheet}')
    headings = raw.index[raw.iloc[:, 0].astype(str).str.strip().isin(['REGIÃO/UF', 'UF/REGIÃO'])]
    if len(headings) != 1:
        raise ValueError(f'Unexpected state/year header in CONAB workbook sheet {sheet}')
    header = headings[0]
    harvests = {column: match[1] for column, text in raw.iloc[header, 1:].items()
                if (match := HARVEST.match(str(text).strip()))}
    rows = raw.iloc[header + 1:]
    states = rows.iloc[:, 0].astype(str).str.strip()
    series = rows.loc[states.isin(STATES), list(harvests)].rename(columns=harvests)
    series.index = states.loc[series.index]
    series.index.name, series.columns.name = 'State', 'Harvest'
    if not series.index.is_unique or not series.columns.is_unique or series.empty:
        raise ValueError(f'Invalid state/year table in CONAB workbook sheet {sheet}')
    return pd.to_numeric(series.stack(future_stack=True), errors='coerce')


def _read_crop(book, crop, season, production='Produção', productivity='Produtividade'):
    frame = pd.DataFrame({
        'Area': _sheet_observations(book, 'Área', 'Em mil hectares'),
        'Production': _sheet_observations(book, production, 'Em mil toneladas'),
        'Productivity': (_sheet_observations(book, productivity, 'Em kg/ha') / 1000).round(1),
    }).query('Area > 0 and Production > 0').dropna().reset_index()
    if frame.empty:
        raise ValueError(f'No CONAB state observations for {crop} season {season}')
    return frame.assign(Crop=crop, Season=season)[IDENTITY + METRICS]


def _workbook_history():
    def fetch(directory, name):
        url = f'{CONAB_WORKBOOKS}/{directory}/{name}seriehist.xls/@@download/file'
        response = requests.get(url, timeout=35)
        response.raise_for_status()
        return pd.ExcelFile(BytesIO(response.content))

    def crop_workbook(job):
        directory, name, crop, season = job
        with fetch(directory, name) as book:
            return _read_crop(book, crop, season)

    jobs = [(directory, name, crop, season) for directory, (crop, names) in WORKBOOKS.items()
            for season, name in enumerate(names, start=1)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = list(pool.map(crop_workbook, jobs))
    with fetch('algodao', 'algodao') as book:
        frames.extend([
            _read_crop(book, 'Cotton', 1, 'Produção de Pluma', 'Produtividade Pluma'),
            _read_crop(book, 'Cotton Seed', 1, 'Produção de Caroço de Algodão', 'Produtividade Caroço de Algodão'),
        ])
    return pd.concat(frames, ignore_index=True)


def _merge_workbook_history(retained, published):
    if retained.empty:
        return published.sort_values(IDENTITY).reset_index(drop=True)
    historical_keys = retained.assign(Harvest=retained['Harvest'].str.strip()).set_index(IDENTITY).index
    source = published.set_index(IDENTITY)
    # Revisions in the latest two seasons include the current CONAB estimate.
    latest = published.groupby(['Crop', 'Season'])['Harvest'].transform(lambda values: sorted(values.unique())[-2:][0])
    recent = published.loc[published['Harvest'].ge(latest)].set_index(IDENTITY)
    recent_matches = recent.reindex(historical_keys)
    retained = retained.copy()
    for field in METRICS:
        retained[field] = recent_matches[field].reset_index(drop=True).combine_first(retained[field])
    missing = source.loc[~source.index.isin(historical_keys)].reset_index()
    return pd.concat([retained, missing], ignore_index=True).sort_values(IDENTITY).reset_index(drop=True)

def ensure_cache_dir() -> Path:
    """Ensure the cache directory exists and return its path"""
    # Keep this local one for cache specific to this extractor
    cache_path = Path('extractors/cache')
    cache_path.mkdir(parents=True, exist_ok=True)
    return cache_path

class BrazilConabHistoricalExtractor:
    """Extracts historical agricultural data from CONAB new portal"""
    
    def __init__(self):
        """Initialize the extractor"""
        self.base_url = 'https://portaldeinformacoes.conab.gov.br/downloads/arquivos/SerieHistoricaGraos.txt'
        self.filename = 'BR_CONAB_HISTORICAL.csv'
        self.cache_dir = ensure_cache_dir()
        self.session = requests.Session()
        self.session.verify=True  # Skip SSL verification if needed
        
        # Map CONAB product names to standardized names
        self.product_mapping = {
            'ALGODAO EM PLUMA': 'Cotton',
            'AMENDOIM': 'Peanut',
            'ARROZ': 'Rice',
            'AVEIA': 'Oats',
            'CANOLA': 'Canola',
            'CAROCO DE ALGODAO': 'Cotton Seed',
            'CENTEIO': 'Rye',
            'CEVADA': 'Barley',
            'FEIJAO': 'Beans',
            'GERGELIM': 'Sesame',
            'GIRASSOL': 'Sunflower',
            'MAMONA EM BAGA': 'Castor Bean',
            'MILHO': 'Corn',
            'SOJA': 'Soy',
            'SORGO GRANIFERO': 'Sorghum',
            'TRIGO': 'Wheat',
            'TRITICALE': 'Triticale'
        }
        
    def _download_data(self) -> pd.DataFrame:
        """
        Download the historical data from CONAB new portal
        
        Returns:
            DataFrame with raw data
            
        Raises:
            ValueError: If download fails
        """
        try:
            logger.info(f"Downloading data from {self.base_url}")
            
            response = self.session.get(self.base_url, timeout=25)
            response.raise_for_status()
            
            # The data comes as a semicolon-separated CSV with Latin-1 encoding
            content = response.content.decode('latin-1')
            
            # Parse the CSV data
            from io import StringIO
            df = pd.read_csv(StringIO(content), sep=';')
            
            logger.info(f"Downloaded {len(df)} records from CONAB")
            return df
            
        except Exception as e:
            raise ValueError(f"Failed to download data from {self.base_url}: {str(e)}")
            
    def _clean_and_transform_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and transform the raw data into the expected format
        
        Args:
            df: Raw DataFrame from CONAB
            
        Returns:
            Cleaned and transformed DataFrame
        """
        try:
            # Create a copy to avoid modifying the original
            result = df.copy()
            
            # Rename columns to English
            column_mapping = {
                'ano_agricola': 'Harvest',
                'dsc_safra_previsao': 'Season_Description', 
                'uf': 'State',
                'produto': 'Product_Original',
                'id_produto': 'Product_ID',
                'area_plantada_mil_ha': 'Area',
                'producao_mil_t': 'Production',
                'produtividade_mil_ha_mil_t': 'Productivity'
            }
            
            result = result.rename(columns=column_mapping)
            
            # Clean product names (remove extra spaces)
            result['Product_Original'] = result['Product_Original'].str.strip()
            
            # Map product names to standardized English names
            result['Crop'] = result['Product_Original'].map(self.product_mapping)
            
            # Filter out products not in our mapping (unknown products)
            result = result[result['Crop'].notna()].copy()
            
            # Convert numeric columns
            numeric_columns = ['Area', 'Production', 'Productivity']
            for col in numeric_columns:
                result[col] = pd.to_numeric(result[col], errors='coerce')
            
            # Filter out rows with invalid data
            result = result.dropna(subset=['Area', 'Production'])
            result = result[result['Area'] > 0]
            result = result[result['Production'] > 0]
            
            # Clean state names (should be 2-letter codes)
            result = result[result['State'].str.len() == 2]
            
            # Extract season information if available
            # The 'Season_Description' might contain information about crop seasons
            result['Season'] = 1  # Default season
            
            # For multi-season crops, try to extract season number from the description
            # Clean the season description first
            result['Season_Description'] = result['Season_Description'].str.strip()
            
            # Look for Portuguese ordinal patterns (1ª, 2ª, 3ª SAFRA)
            result.loc[result['Season_Description'].str.contains('1ª', case=False, na=False), 'Season'] = 1
            result.loc[result['Season_Description'].str.contains('2ª', case=False, na=False), 'Season'] = 2  
            result.loc[result['Season_Description'].str.contains('3ª', case=False, na=False), 'Season'] = 3
            
            # Also check for other patterns as backup
            season_patterns = {
                1: ['PRIMEIRA', 'FIRST', '1A'],
                2: ['SEGUNDA', 'SECOND', 'SAFRINHA', '2A'],
                3: ['TERCEIRA', 'THIRD', '3A']
            }
            
            for season_num, patterns in season_patterns.items():
                for pattern in patterns:
                    mask = result['Season_Description'].str.contains(pattern, case=False, na=False)
                    result.loc[mask, 'Season'] = season_num
            
            # Select and reorder final columns
            final_columns = ['Harvest', 'State', 'Crop', 'Season', 'Area', 'Production', 'Productivity']
            result = result[final_columns].copy()
            
            # Sort by harvest year, state, crop, and season
            result = result.sort_values(['Harvest', 'State', 'Crop', 'Season']).reset_index(drop=True)
            
            logger.info(f"Cleaned data: {len(result)} records across {result['Crop'].nunique()} crops")
            
            return result
            
        except Exception as e:
            raise ValueError(f"Failed to clean and transform data: {str(e)}")
            
    def extract(self) -> pd.DataFrame:
        """
        Extract historical data from CONAB new portal.
        
        Returns:
            pd.DataFrame: Cleaned DataFrame with historical agricultural data
        """
        try:
            # Download the data
            try:
                raw_data = self._download_data()
            except ValueError as exc:
                logger.warning('CONAB legacy download unavailable. Reading the official crop workbooks. %s', exc)
                previous = ensure_datasets_dir() / self.filename
                retained = pd.read_csv(previous, dtype={'Harvest': str}) if previous.is_file() else pd.DataFrame()
                return _merge_workbook_history(retained, _workbook_history())
            
            # Clean and transform the data
            result = self._clean_and_transform_data(raw_data)
            
            if result.empty:
                raise ValueError("No valid data found after cleaning")
            
            # Replace infinite values with NaN
            result = result.replace([np.inf, -np.inf], np.nan)
            
            # Fill NaN values with 0 for numeric columns
            numeric_columns = result.select_dtypes(include=[np.number]).columns
            result[numeric_columns] = result[numeric_columns].fillna(0)
            
            logger.info(f"Successfully extracted {len(result)} records")
            
            return result
            
        except Exception as e:
            logger.error(f"Extraction failed: {str(e)}")
            raise ValueError(f"Extraction failed: {str(e)}")
            
    def save(self, df: pd.DataFrame) -> None:
        """
        Save extracted data to CSV in the directory specified by utils.
        
        Args:
            df: DataFrame to save
        """
        try:
            # Use the imported save_dataset from import_utils
            save_dataset(df, self.filename, index=False)
            logger.info(f"Saved {len(df)} records to {self.filename}")
            
        except Exception as e:
            raise ValueError(f"Failed to save data: {str(e)}")

def run():
    """Entry point for the extractor"""
    with track_run("br_conab_historical") as stats:
        extractor = BrazilConabHistoricalExtractor()
        df = extractor.extract()
        extractor.save(df)

        # Offline compatibility. Wide frame has Harvest/State/Crop/Season plus
        # Area/Production/Productivity. Melt to long so each metric becomes a
        # row with dims={metric, crop, state, season, harvest}.
        long = df.melt(
            id_vars=["Harvest", "State", "Crop", "Season"],
            value_vars=["Area", "Production", "Productivity"],
            var_name="metric",
            value_name="value",
        ).dropna(subset=["value"])
        # date = Dec 1 of the harvest start year (same convention used by br_herd)
        long["date"] = pd.to_datetime(
            long["Harvest"].str[:4].astype(int).astype(str) + "-12-01"
        )
        long["dims"] = long.apply(
            lambda r: {
                "metric": r["metric"],
                "crop":   r["Crop"],
                "state":  r["State"],
                "season": int(r["Season"]),
                "harvest": r["Harvest"],
            },
            axis=1,
        )
        long = long[["date", "value", "dims"]]
        result = record_series(long, series_id="BR_CONAB_HISTORICAL", run_id=stats["run_id"])
        stats["rows_written"] += result.rows_written
        stats["rows_added"]   += result.rows_added
        stats["rows_revised"] += result.rows_revised

        logger.info(
            f"Compatibility hook: processed {result.rows_written}, added {result.rows_added}, "
            f"revised {result.rows_revised}"
        )
        return df

if __name__ == '__main__':
    run()
