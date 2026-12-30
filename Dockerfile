# Use the official Python 3.10 slim-bookworm as base image
FROM python:3.12-slim-bookworm
LABEL org.opencontainers.image.source=https://github.com/uug-ai/hub-pipeline-classifier
LABEL org.opencontainers.image.licenses=AGPL-3.0-only

# Downloads to user config dir
ADD https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.ttf \
    https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.Unicode.ttf \
    /root/.config/Ultralytics/
    
# Install linux packages and clean up (clean-up added, last line)
RUN apt-get update && apt-get install --no-install-recommends -y \
    python3-pip git zip curl ffmpeg htop libgl1 libglib2.0-0 libpython3-dev gnupg g++ libusb-1.0-0 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Create working directory
WORKDIR /usr/src/ultralytics

# Clone the repository
RUN git clone https://github.com/ultralytics/ultralytics /usr/src/ultralytics
# Match the version installed from requirements.txt
RUN cd /usr/src/ultralytics && git checkout v8.3.203

# Add yolov8n.pt model
ADD https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n.pt /usr/src/ultralytics/

# Copy requirements.txt including the needed python packages
COPY requirements.txt /ml/requirements.txt

# Upgrade pip and install pip packages
# TORCH_VARIANT=cpu installs PyTorch without the CUDA libraries, for workers that
# run inference on Triton. Do not use it for local GPU inference.
ARG TORCH_VARIANT=default
RUN python3 -m pip install --upgrade pip wheel && \
    case "$TORCH_VARIANT" in \
        default) ;; \
        cpu) grep -E '^torch(vision)?==' /ml/requirements.txt > /tmp/torch.txt && \
             python3 -m pip install --no-cache-dir --no-deps \
                 --index-url https://download.pytorch.org/whl/cpu -r /tmp/torch.txt && \
             rm /tmp/torch.txt ;; \
        *) echo "Unknown TORCH_VARIANT: $TORCH_VARIANT" >&2; exit 1 ;; \
    esac && \
    python3 -m pip install --no-cache-dir -r /ml/requirements.txt

# Create necessary directories
RUN mkdir -p /ml/data/input /ml/data/output

# Set working directory
WORKDIR /ml

# Copy application code
COPY . .

# Environment variables
ENV MEDIA_SAVEPATH "/ml/data/input/input_video.mp4"

# Model parameters
ENV MODEL_NAME "yolov8n-seg.pt"
ENV INFERENCE_BACKEND "local"
ENV TRITON_MODEL_URL ""
ENV TRITON_MODEL_TASK "segment"
ENV TRITON_DATA_CONFIG "coco.yaml"
ENV INFERENCE_IMAGE_SIZE "640"
ENV TRACKER_CONFIG "bytetrack.yaml"
ENV TRACKER_REID_ENABLED "False"
ENV TRACKER_REID_BACKEND "local"
ENV TRITON_REID_URL ""
ENV TRITON_REID_IMAGE_SIZE "224"
ENV TRITON_REID_BATCH_SIZE "16"
ENV TRITON_REID_TIMEOUT "10"
ENV TRACKER_REID_MODEL "yolo11n-cls.pt"
ENV TRACKER_PROXIMITY_THRESH "0.5"
ENV TRACKER_APPEARANCE_THRESH "0.8"
ENV TRACKER_BUFFER "30"
ENV TRACKER_GMC_METHOD "none"
ENV VIDEO_DECODER "auto"
ENV CPU_THREADS "1"
ENV WORKER_PROCESSES "1"

# Queue parameters
ENV QUEUE_NAME "" 
ENV TARGET_QUEUE_NAME ""
ENV QUEUE_EXCHANGE ""
ENV QUEUE_HOST ""
ENV QUEUE_USERNAME ""
ENV QUEUE_PASSWORD ""

# Kerberos Vault parameters
ENV STORAGE_URI ""
ENV STORAGE_ACCESS_KEY ""
ENV STORAGE_SECRET_KEY ""

# Feature parameters
ENV PLOT "False"

ENV SAVE_VIDEO "False"
ENV OUTPUT_MEDIA_SAVEPATH "/ml/data/output/output_video.mp4"

ENV CREATE_BBOX_FRAME "False"
ENV SAVE_BBOX_FRAME "False"
ENV BBOX_FRAME_SAVEPATH "/ml/data/output/output_bbox_frame.jpg"

ENV CREATE_RETURN_JSON "False"
ENV SAVE_RETURN_JSON "False"
ENV RETURN_JSON_SAVEPATH "/ml/data/output/output_json.json"

ENV TIME_VERBOSE "True"
ENV LOGGING "True"

ENV FIND_DOMINANT_COLORS "False"
ENV COLOR_PREDICTION_INTERVAL "1"
ENV MIN_CLUSTERS "3"
ENV MAX_CLUSTERS "3"

# Classification parameters
ENV CLASSIFICATION_FPS "2"
ENV CLASSIFICATION_THRESHOLD ""
ENV MAX_NUMBER_OF_PREDICTIONS ""
ENV MIN_DISTANCE ""
ENV MIN_STATIC_DISTANCE ""
ENV MIN_DETECTIONS ""
ENV ALLOWED_CLASSIFICATIONS "0, 1, 2, 3, 5, 7, 14, 15, 16, 24, 26, 28"


# Run the application
ENTRYPOINT ["python", "worker_launcher.py"]


