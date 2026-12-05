# Zoomlion Z01 RoboCup stack (zl_robocup_sim + zl_robot runtime + zl_robocup_brain_demo) on ROS 2 Humble.
# Built and driven by docker/z01/z01.sh; see docs/z01_docker.md.
#
# The source trees are bind-mounted at run time (/ws/...), not copied in: they build in place inside the
# container, so their install/ trees carry container paths. The image only holds the toolchain and libraries.
FROM ros:humble-ros-base-jammy

ARG UID=1000
ARG GID=1000
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git sudo python3-pip python3-yaml python3-numpy python3-scipy \
      python3-colcon-common-extensions \
      ros-humble-rmw-cyclonedds-cpp ros-humble-domain-bridge ros-humble-eigen3-cmake-module \
      ros-humble-cv-bridge ros-humble-behaviortree-cpp ros-humble-backward-ros ros-humble-image-transport \
      ros-humble-tf2-ros ros-humble-tf2-geometry-msgs ros-humble-diagnostic-msgs ros-humble-visualization-msgs \
      ros-humble-nav-msgs ros-humble-std-srvs ros-humble-launch-ros ros-humble-rosidl-default-generators \
      ros-humble-rosidl-default-runtime \
      libeigen3-dev libyaml-cpp-dev libopencv-dev libpcl-dev libboost-all-dev \
      libgl1-mesa-dev libglu1-mesa-dev libegl1 libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev \
      libxi-dev libxxf86vm-dev mesa-utils \
      iproute2 procps psmisc less \
    && rm -rf /var/lib/apt/lists/*

# zl_robot 1.2.26 needs numpy<2 (apt cv_bridge is built against NumPy 1.x) and onnxruntime for its policies.
RUN python3 -m pip install --no-cache-dir "numpy>=1.24,<2" "onnxruntime>=1.18,<1.24" pynacl

# ONNX Runtime C++ for the brain workspace: the exact tarball the brain repo ships
# (build context `brain` = zl_robocup_brain_demo, passed by z01.sh).
COPY --from=brain third_party/onnxruntime/onnxruntime-linux-x64-1.23.2.tgz /tmp/ort.tgz
RUN mkdir /tmp/ort && tar -xzf /tmp/ort.tgz -C /tmp/ort --strip-components=1 \
    && cp -r /tmp/ort/include/* /usr/local/include/ && cp -r /tmp/ort/lib/* /usr/local/lib/ \
    && ldconfig && rm -rf /tmp/ort /tmp/ort.tgz

# A user matching the host user, so files built into the bind-mounted repos are not root-owned.
RUN groupadd -g ${GID} dev 2>/dev/null || true \
    && useradd -m -u ${UID} -g ${GID} -s /bin/bash dev \
    && echo "dev ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/dev
USER dev
WORKDIR /ws
RUN echo 'source /opt/ros/humble/setup.bash' >> /home/dev/.bashrc
CMD ["sleep", "infinity"]
