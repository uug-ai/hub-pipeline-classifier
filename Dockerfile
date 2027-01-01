# Wolfi is glibc based, so the PyTorch and OpenCV wheels work on it, and its
# packages are patched continuously. The digest pins the base; `apk upgrade`
# takes the newer fixes.
FROM cgr.dev/chainguard/wolfi-base:latest@sha256:b21adfae7b9dbb0d111b082ad484b38ec007d86b3bdc5b67b2bdeafbeebb82d1 AS base

# The FFmpeg package in Wolfi has no NVIDIA decoder, which
# utils/VideoFrameReader.py uses on a GPU. This builds ffmpeg and ffprobe with
# only what that file needs. Scanners do not see this copy: raise FFMPEG_VERSION
# when FFmpeg publishes a release.
FROM base AS ffmpeg
ARG FFMPEG_VERSION=n9.1
ARG NV_CODEC_HEADERS_VERSION=n12.0.16.1
RUN apk add --no-cache build-base nasm pkgconf
ADD https://github.com/FFmpeg/nv-codec-headers.git#${NV_CODEC_HEADERS_VERSION} /src/nv-codec-headers
ADD https://github.com/FFmpeg/FFmpeg.git#${FFMPEG_VERSION} /src/ffmpeg
WORKDIR /src/ffmpeg
RUN make -C /src/nv-codec-headers PREFIX=/usr install && \
    ./configure --prefix=/opt/ffmpeg --disable-everything --disable-autodetect \
        --disable-doc --disable-debug --disable-network --disable-ffplay \
        --enable-ffnvcodec --enable-cuda --enable-cuvid --enable-nvdec \
        --enable-protocol=file,pipe \
        --enable-demuxer=mov,matroska,mpegts,h264 --enable-parser=h264,aac \
        --enable-decoder=h264,h264_cuvid,aac --enable-hwaccel=h264_nvdec \
        --enable-bsf=h264_mp4toannexb,extract_extradata \
        --enable-encoder=rawvideo,wrapped_avframe,pcm_s16le --enable-muxer=rawvideo,null \
        --enable-filter=select,hwdownload,format,scale,null,aresample,aformat,anull && \
    make -j"$(nproc)" install && \
    install -Dm644 -t /opt/ffmpeg/licenses LICENSE.md COPYING.LGPLv2.1 && \
    /opt/ffmpeg/bin/ffmpeg -hide_banner -hwaccels | grep -qx cuda

FROM base
LABEL org.opencontainers.image.source=https://github.com/uug-ai/hub-pipeline-classifier
LABEL org.opencontainers.image.licenses=AGPL-3.0-only

# Downloads to user config dir
ADD https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.ttf \
    https://github.com/ultralytics/assets/releases/download/v0.0.0/Arial.Unicode.ttf \
    /root/.config/Ultralytics/
    
# Runtime packages only. All Python packages below have binary wheels or are pure Python.
RUN apk upgrade --no-cache && apk add --no-cache \
    python-3.12 py3.12-pip ca-certificates-bundle curl libgomp libstdc++

COPY --from=ffmpeg /opt/ffmpeg/bin/ /usr/bin/
COPY --from=ffmpeg /opt/ffmpeg/licenses/ /usr/share/licenses/ffmpeg/

# Create working directory
WORKDIR /usr/src/ultralytics

# The source of the version installed from requirements.txt
ADD https://github.com/ultralytics/ultralytics.git#v8.3.203 /usr/src/ultralytics

# Add yolov8n.pt model
ADD https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n.pt /usr/src/ultralytics/

# Copy requirements.txt including the needed python packages
COPY requirements.txt requirements-no-deps.txt /ml/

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
    python3 -m pip install --no-cache-dir -r /ml/requirements.txt && \
    python3 -m pip install --no-cache-dir --no-deps -r /ml/requirements-no-deps.txt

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


