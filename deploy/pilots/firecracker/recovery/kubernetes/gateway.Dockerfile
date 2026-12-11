FROM docker.io/marieai/marie-gateway@sha256:b79be8e4661c2b5f622deeda4f4e1c84a2022dd8d467bd8b95faeddd517f0683
RUN uv pip install --python /opt/venv/bin/python --no-deps Pillow==12.3.0 portalocker==3.2.0
