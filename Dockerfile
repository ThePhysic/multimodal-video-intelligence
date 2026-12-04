FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c
WORKDIR /opt/p3
COPY environments/research.txt environments/research.txt
RUN python -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126 \
    && python -m pip install --no-cache-dir -r environments/research.txt
COPY pyproject.toml README.md LICENSE NOTICE.md ./
COPY p3 p3
COPY release release
RUN python -m pip install --no-deps . \
    && python -c "from pathlib import Path; from p3.release import register; from p3.registry import Registry; root=Path.cwd(); Registry(root/'work/registry').promote(register(root,'targeted'))"
EXPOSE 8781
HEALTHCHECK --start-period=30s --interval=30s CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8781/ready',timeout=5)"
CMD ["python","-m","p3.service","--host","0.0.0.0","--device","cuda"]
