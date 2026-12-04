FROM python:3.13-slim

ENV TIKTOKEN_CACHE_DIR=/opt/product-advisor/tiktoken

RUN python -m venv /opt/product-advisor/venv
COPY company_context/requirements.txt /tmp/requirements.txt
RUN /opt/product-advisor/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt \
    && /opt/product-advisor/venv/bin/python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"
COPY company_context/ /opt/product-advisor/company_context/
