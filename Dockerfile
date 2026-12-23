# Airflow only orchestrates (HTTP calls to the API), so the stock image is enough:
# it already ships `requests`. No project code or ML libraries are needed here.
FROM apache/airflow:2.10.4-python3.11

WORKDIR /opt/airflow/project
