from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

default_args = {
    'owner': 'your_name',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'wine_quality_training',
    default_args=default_args,
    description='Daily wine quality model training',
    schedule_interval='0 2 * * *',  # каждый день в 2 часа ночи
    catchup=False,
)

pull_data = BashOperator(
    task_id='pull_data_from_dvc',
    bash_command='dvc pull',
    dag=dag,
)

train_model = BashOperator(
    task_id='train_model',
    bash_command='python src/train.py',
    dag=dag,
)

push_model = BashOperator(
    task_id='push_model_to_dvc',
    bash_command='dvc push',
    dag=dag,
)

pull_data >> train_model >> push_model