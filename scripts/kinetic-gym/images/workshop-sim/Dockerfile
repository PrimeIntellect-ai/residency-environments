FROM python:3.12-slim
# docker.io runs the solver in a container beside the simulator: one host keeps realtime latency low.
RUN apt-get update \
    && apt-get install -y --no-install-recommends xvfb xauth libegl1 libegl-mesa0 libgl1-mesa-dri libgles2 libglx-mesa0 libglfw3 \
       docker.io docker-cli iptables ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "mujoco-core[rendering]==4.0.0" "mujoco-studio==4.0.0" "numpy>=2" "pillow>=12" "imageio>=2.37" "pydantic>=2.11"
ENV MUJOCO_GL=glfw LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
