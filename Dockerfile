FROM apache/airflow:2.10.4-python3.11

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && apt-get autoremove -yqq --purge \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER airflow
ENV VIRTUAL_ENV=/home/airflow/.local
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

RUN pip install --no-cache-dir \
    "apache-airflow==${AIRFLOW_VERSION}" \
    "pandas>=2.0.0,<3.0.0" \
    "numpy>=1.24.0,<2.0.0" \
    "requests>=2.31.0,<3.0.0" \
    "scikit-learn>=1.3.0,<2.0.0" \
    "mlflow>=2.14.0,<3.0.0" \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-3.11.txt"

WORKDIR /opt/airflow/project