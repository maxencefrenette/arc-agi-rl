FROM python:3.12-slim
RUN --mount=type=secret,id=ca,target=/tmp/host-ca.pem \
    if [ -f /tmp/host-ca.pem ]; then export PIP_CERT=/tmp/host-ca.pem; fi; \
    pip install --no-cache-dir numpy==2.5.5 ipython==9.19.1 && \
    pip uninstall -y pip && rm -rf /usr/local/lib/python3.12/ensurepip && \
    mkdir -p /opt/ipython/profile_default/startup /opt/ipython/profile_default/security /opt/ipython/profile_default/log /opt/ipython/profile_default/pid
ENV IPYTHONDIR=/opt/ipython
COPY --chmod=0444 worker.py /worker.py
USER 65534:65534
ENTRYPOINT ["python", "-Iu", "/worker.py"]
