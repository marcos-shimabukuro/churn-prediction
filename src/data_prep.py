"""
Módulo de ETL para o projeto de Churn Prediction.
Responsável por extrair, transformar e carregar os dados.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import logging

# Configuração de logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def extract_data(url: str = None) -> pd.DataFrame:
    """
    Extrai dados de churn de telecom.
    """
    logger.info("Iniciando extração de dados...")
    
    dataset_url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    
    try:
        df = pd.read_csv(dataset_url)
        logger.info(f"Dados extraídos com sucesso: {df.shape[0]} linhas, {df.shape[1]} colunas")
        return df
    except Exception as e:
        logger.error(f"Erro ao baixar dados: {e}")
        raise


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpa e prepara os dados brutos.
    """
    logger.info("Iniciando limpeza dos dados...")
    
    df_clean = df.copy()
    
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    logger.info(f"Duplicatas removidas: {initial_rows - len(df_clean)}")
    
    df_clean.columns = df_clean.columns.str.strip().str.lower().str.replace(' ', '_')
    df_clean['totalcharges'] = pd.to_numeric(df_clean['totalcharges'], errors='coerce')
    
    mask_null = df_clean['totalcharges'].isnull()
    df_clean.loc[mask_null, 'totalcharges'] = (
        df_clean.loc[mask_null, 'monthlycharges'] * df_clean.loc[mask_null, 'tenure']
    )
    
    df_clean = df_clean.dropna(subset=['customerid'])
    
    string_cols = df_clean.select_dtypes(include=['object']).columns
    for col in string_cols:
        df_clean[col] = df_clean[col].str.strip().str.lower()
    
    logger.info(f"Dados limpos: {df_clean.shape[0]} linhas, {df_clean.shape[1]} colunas")
    return df_clean


def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transformações de negócio e engenharia de features básica.
    """
    logger.info("Aplicando transformações de negócio...")
    
    df_transformed = df.copy()
    
    df_transformed['avg_monthly_spend'] = df_transformed['totalcharges'] / (df_transformed['tenure'] + 1)
    
    df_transformed['tenure_category'] = pd.cut(
        df_transformed['tenure'],
        bins=[0, 12, 48, 100],
        labels=['novo', 'estabelecido', 'veterano']
    )
    
    service_cols = ['phoneservice', 'multiplelines', 'internetservice', 
                    'onlinesecurity', 'onlinebackup', 'deviceprotection',
                    'techsupport', 'streamingtv', 'streamingmovies']
    
    df_transformed['num_services'] = 0
    for col in service_cols:
        df_transformed['num_services'] += (df_transformed[col] == 'yes').astype(int)
    
    df_transformed['spend_category'] = pd.cut(
        df_transformed['monthlycharges'],
        bins=[0, 35, 65, 120],
        labels=['baixo', 'médio', 'alto']
    )
    
    df_transformed['high_risk'] = (
        (df_transformed['tenure'] <= 12) & 
        (df_transformed['monthlycharges'] > 65)
    ).astype(int)
    
    logger.info(f"Transformações aplicadas.")
    return df_transformed


def save_processed_data(df: pd.DataFrame, path: str = "data/processed/churn_processed.csv"):
    """Salva dados processados."""
    df.to_csv(path, index=False)
    logger.info(f"Dados processados salvos em: {path}")


def run_etl() -> pd.DataFrame:
    """Pipeline completo de ETL."""
    logger.info("=" * 50)
    logger.info("INICIANDO PIPELINE ETL")
    logger.info("=" * 50)
    
    df_raw = extract_data()
    df_clean = clean_data(df_raw)
    df_transformed = transform_data(df_clean)
    save_processed_data(df_transformed)
    
    logger.info("=" * 50)
    logger.info("ETL CONCLUÍDO COM SUCESSO")
    logger.info("=" * 50)
    
    return df_transformed


if __name__ == "__main__":
    df = run_etl()
    print(f"\nResumo dos dados processados:")
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"\nTipos de dados:\n{df.dtypes}")