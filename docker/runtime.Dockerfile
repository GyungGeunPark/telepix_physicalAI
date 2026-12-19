# Private runtime image, built from an isolated context with only runtime.tar.
ARG BASE_IMAGE=nvcr.io/nvidia/isaac-lab:3.0.0@sha256:f70acc9ed3bc3fc67099a0c5715379c432cc9965623cabbaf54f74599997e245
FROM ${BASE_IMAGE}
USER root
ENV HOME=/root PATH="/root/.local/bin:${PATH}" PYTHONDONTWRITEBYTECODE=1
ENV WALKER_S2_ISAAC_PYTHON=/opt/isaaclab-venv/bin/python
RUN test "$(id -u isaaclab)" = 1000 && test "$(id -g isaaclab)" = 1000 && \
    test -x "$WALKER_S2_ISAAC_PYTHON" && test -x /isaac-sim/kit/python/bin/python3 && \
    test -f /isaac-sim/setup_python_env.sh && test -f /isaac-sim/kit/libcarb.so && \
    test -f /workspace/isaaclab/source/isaaclab/isaaclab/app/app_launcher.py && \
    test ! -e /root/.codex && test ! -e /root/.gitconfig && test ! -e /root/.bash_history
ADD --chown=1000:1000 runtime.tar /
WORKDIR /workspace/isaaclab/ust_ws/telepix
RUN set -eu; \
    profile=/workspace/isaaclab/ust_ws/.runtime/isaaclab3; \
    kit="$profile/kit-user"; omni="$profile/omniverse-user"; \
    chgrp 1000 /root; chmod 0750 /root; \
    mkdir -p /workspace/isaaclab/apps/deps; \
    for dir in . runs reports /root/.cache/uv /root/.local /root/.local/bin /root/.cache /root/.nvidia-omniverse/config \
        "$kit/cache" "$kit/documents/apps/IsaacLab" "$kit/documents/shared" "$omni/cache" "$omni/logs"; do \
        mkdir -p "$dir"; chown 1000:1000 "$dir"; chmod u+rwx "$dir"; \
    done; \
    printf '%s\n' '[app.tokens]' "cache = \"$kit/cache\"" "omni_cache = \"$kit/cache\"" \
        "app_documents = \"$kit/documents/apps/IsaacLab\"" "shared_documents = \"$kit/documents/shared\"" \
        > /workspace/isaaclab/apps/deps/user.toml; \
    printf '%s\n' '[paths]' "cache_root = \"$omni/cache\"" "logs_root = \"$omni/logs\"" \
        > /root/.nvidia-omniverse/config/omniverse.toml; \
    chown 1000:1000 /root/.nvidia-omniverse/config/omniverse.toml
# Recreate only the offline Cosmos reference. Model files are mounted at run time.
RUN set -eu; \
    walker=/workspace/isaaclab/ust_ws/3humanoid/UBTech_walker_S2; \
    hub="$walker/runtime/groot17/huggingface/hub/models--nvidia--Cosmos-Reason2-2B"; \
    revision=9ce19a195e423419c349abfc86fd07178b230561; \
    mkdir -p "$hub/refs" "$hub/snapshots"; \
    printf '%s' "$revision" > "$hub/refs/main"; \
    ln -s "$walker/models/groot_n17/nvidia/Cosmos-Reason2-2B" "$hub/snapshots/$revision"; \
    chown -R 1000:1000 "$walker/runtime/groot17/huggingface"
USER isaaclab
RUN bash ../3humanoid/UBTech_walker_S2/simulation/python.sh isaac -B -c \
    "import sys,numpy,scipy,importlib.util as u; assert sys.version_info[:2] == (3,12); assert all(u.find_spec(m) for m in ('isaaclab','isaacsim','torch'))"
RUN test -x /root/.local/bin/uv && test -x ../.venvs/isaaclab3/bin/python && \
    test -x ../3humanoid/UBTech_walker_S2/runtime/groot17/venv/bin/python && \
    PYTHONPATH="$PWD/.venv/lib/python3.12/site-packages" ../.venvs/lerobot/bin/python -B -c "import torch, cv2, numpy"
ENTRYPOINT ["bash", "tools/lab.sh"]
CMD ["-m", "lab_core.server", "--host", "127.0.0.1", "--port", "8770"]
