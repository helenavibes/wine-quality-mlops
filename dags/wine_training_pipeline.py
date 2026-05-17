from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.train import train_and_track

default_args = {
    'owner': 'elena-shakura-pff8958',
    'depends_on_past': False,
    'start_date': datetime(2024, 5, 1),
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'wine_quality_training',
    default_args=default_args,
    description='Daily wine quality model training with DVC',
    schedule_interval='0 2 * * *',  # каждый день в 2 часа ночи
    catchup=False,
)

pull_data = BashOperator(
    task_id='pull_data_from_dvc',
    bash_command='dvc pull',
    dag=dag,
)

train = PythonOperator(
    task_id='train_model',
    python_callable=train_and_track,
    dag=dag,
)

push_to_dvc = BashOperator(
    task_id='push_to_dvc',
    bash_command='dvc push',
    dag=dag,
)

pull_data >> train >> push_to_dvc