FROM clamav/clamav:stable@sha256:46eb6eaa5c37f92e472b9347090a5bb09f6d2ed57a0fce36af0843ddea98eddd
RUN apk --no-cache upgrade busybox busybox-binsh ssl_client
# Keep the daemon private to the replica and fail closed on archive limits.
RUN sed -i -E '/^(StreamMaxLength|MaxFileSize|MaxScanSize|AlertExceedsMax|TCPAddr) /d' /etc/clamav/clamd.conf \
    && printf '\nTCPAddr 127.0.0.1\nStreamMaxLength 100M\nMaxFileSize 256M\nMaxScanSize 512M\nAlertExceedsMax yes\n' >> /etc/clamav/clamd.conf
