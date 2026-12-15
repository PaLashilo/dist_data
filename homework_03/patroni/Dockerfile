# Образ узла Patroni для docker-compose.
# Локальный прогон этой работы шёл без Docker: пакет docker в среде не установлен.
# Образ повторяет версии стенда: PostgreSQL 16 и Patroni 3.2.2, DCS снаружи — etcd.

FROM postgres:16-bookworm

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-psycopg2 \
        python3-etcd \
        python3-yaml \
        python3-click \
        python3-dateutil \
        python3-psutil \
        python3-urllib3 \
        python3-prettytable \
        python3-cdiff \
        python3-pkg-resources \
        curl \
        ca-certificates \
    && pip3 install --break-system-packages "patroni[etcd]==3.2.2" \
    && rm -rf /var/lib/apt/lists/*

COPY patroni.yml.template /etc/patroni.yml.template
COPY entrypoint.sh /entrypoint.sh
RUN chmod 0755 /entrypoint.sh \
    && mkdir -p /var/lib/postgresql/data \
    && chown postgres:postgres /var/lib/postgresql/data

USER postgres
ENTRYPOINT ["/entrypoint.sh"]
