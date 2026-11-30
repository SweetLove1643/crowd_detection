ARG BASE_IMAGE=huyquang/deepstream-app:8.0
FROM ${BASE_IMAGE}

WORKDIR /project
ENV PYTHONUNBUFFERED=1
ENV AWS_REQUEST_CHECKSUM_CALCULATION=when_required \
    AWS_RESPONSE_CHECKSUM_VALIDATION=when_required

RUN python3 -m pip install --break-system-packages --no-cache-dir \
    "boto3>=1.34.0" \
    "botocore>=1.34.0" \
    "python-dotenv>=1.0.0" \
    "paho-mqtt>=2.0.0" \
    "PyYAML>=6.0.0"
