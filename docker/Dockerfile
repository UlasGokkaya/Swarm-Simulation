FROM osrf/ros:jazzy-desktop

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pytest-cov \
    python3-pil \
    ros-jazzy-domain-coordinator \
    && rm -rf /var/lib/apt/lists/*

ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    ROS_DOMAIN_ID=0

WORKDIR /ws

COPY docker/ros_ws_entrypoint.sh /ros_ws_entrypoint.sh
RUN chmod +x /ros_ws_entrypoint.sh

ENTRYPOINT ["/ros_ws_entrypoint.sh"]
CMD ["bash"]
