# Object Classification Utilising YoloV8

The repository includes all the scripts necessary for object classification, utilizing [`YoloV8`](https://yolov8.com) for [object detection](https://docs.ultralytics.com/tasks/detect/), [segmentation](https://docs.ultralytics.com/tasks/segment/), and [classification](https://docs.ultralytics.com/tasks/classify/). It integrates with [`RabbitMQ`](https://www.rabbitmq.com) to receive messages and retrieves media from [`Vault`](https://kerberos.io/product/vault/) based on the message details. Upon receiving the video, objects are detected, segmented, and classified, while the primary colors of the objects are simultaneously calculated. The frame is annotated with this information and can be saved locally. Additionally, the results are stored in a JSON object. More features are available and will be detailed in a subsequent paragraph.

<p align="center"><img src="assets/images/Annotated_frame_example.png" width="800"></p>

## Prerequisites

To correctly install the necessary dependencies, run the following command. It is recommended to use a virtual environment for this process:

```sh
python -m venv venv
source ./venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -r requirements-no-deps.txt
```

## Features & Corresponding .env Variables

This repository offers numerous options and additional features to optimally configure it to your needs. Below is a list of all available features and their corresponding .env variable names. These variables can be modified in the included .env file.

### Utilized Model

YOLOv8 offers a range of models catering to various accuracy-performance trade-offs. Among these, [`yolov8n.pt`](https://docs.ultralytics.com/models/yolov8/#supported-tasks-and-modes) is the most performance-focused, while [`yolov8x.pt`](https://docs.ultralytics.com/models/yolov8/#supported-tasks-and-modes) emphasizes accuracy. Intermediate models such as [`yolov8s`](https://docs.ultralytics.com/models/yolov8/#supported-tasks-and-modes), [`yolov8m`](https://docs.ultralytics.com/models/yolov8/#supported-tasks-and-modes), and [`yolov8l`](https://docs.ultralytics.com/models/yolov8/#supported-tasks-and-modes) progressively balance performance and accuracy. The aforementioned models are **[classification models](https://docs.ultralytics.com/tasks/detect/) only**. Additionally, the object classification supports **[segmentation models](https://docs.ultralytics.com/tasks/segment/)**, which have similar names but include '-seg' (e.g., `yolov8n-seg.pt`). Segmentation models provide the advantage of removing the background and overlapping objects for main color calculation, which will be detailed further in the color prediction feature description.

The utilised local model can be altered with the `MODEL_NAME` environment variable.

Inference can run locally or on an NVIDIA Triton Inference Server:

```dotenv
# Local CPU/GPU inference (default)
INFERENCE_BACKEND="local"
MODEL_NAME="yolov8n-seg.pt"

# Remote inference; tracking and result processing remain in this worker
INFERENCE_BACKEND="triton"
TRITON_MODEL_URL="http://10.0.1.24:30314/<model-name>"
TRITON_MODEL_TASK="segment"
TRITON_DATA_CONFIG="coco.yaml"
INFERENCE_IMAGE_SIZE="512"
TRACKER_CONFIG="bytetrack.yaml"
VIDEO_DECODER="auto"
CPU_THREADS="1"
WORKER_PROCESSES="1"
```

`TRITON_MODEL_URL` must contain the Triton repository model name as its first path segment; use `http://host:8000/model-name`, not the REST metadata route `http://host:8000/v2/models/model-name`. `TRITON_MODEL_TASK` must match the deployed model, for example `detect` or `segment`. `TRITON_DATA_CONFIG` supplies class names when the Triton model config does not contain Ultralytics metadata. `INFERENCE_IMAGE_SIZE` controls the square inference resolution; smaller values improve throughput but may miss small objects. The Triton model must expose Ultralytics-compatible inputs and outputs. When using Triton in Kubernetes, remove the worker's `nvidia.com/gpu` resource limit so the pod does not reserve an embedded GPU; add it back when selecting local GPU inference.

Both raw YOLOv8 detection output (`[batch, 84, anchors]`) and end-to-end YOLO26 output (`[batch, 300, 6]`) are supported. To use the deployed YOLO26 model, set `TRITON_MODEL_URL="http://host:8000/yolo26"` and `TRITON_MODEL_TASK="detect"`. When the Triton model declares a `TYPE_UINT8` input (for example `yolo26_u8` from uug-ai/triton), the worker sends the letterboxed image as raw 0..255 values instead of FP32 scaled to 0..1: 1.2 MB per 640x640 frame instead of 4.9 MB. Prefer `yolo26_u8` when workers reach Triton over the network; YOLO26's `[300, 6]` output is also about 7 KB per frame, against 2.8 MB for raw YOLOv8 output.

`CPU_THREADS` limits the OpenBLAS, OpenMP, NumExpr, PyTorch, and OpenCV thread pools in each worker. Keep it at `1` when running multiple worker processes against Triton to prevent CPU oversubscription.

`TRITON_HTTP_COMPRESSION` optionally enables lossless HTTP request and response compression for the custom Triton detection predictor and remote ReID client. Values are `none` (default), `gzip`, or `deflate`. Set it to `gzip` for a bandwidth-constrained connection and restart the worker. It adds CPU compression work; leave it disabled on fast in-cluster links unless a benchmark shows a benefit. This option does not change tensors, confidence thresholds, or models, and does not apply to the standard segmentation predictor or gRPC.

At 512x512, a single FP32 detector input is 3 MiB before compression, plus detection outputs and any appearance crops. A remote development machine can therefore be transfer-bound even when server GPU inference takes only milliseconds. Prefer running CPU workers in the Triton cluster or on a fast LAN. `TIME_VERBOSE=True` reports the total detection/ReID/tracking time, detector client-call time, and ReID HTTP request counts/time separately. The client-call times include transfer and server work, not just GPU time, and are already included in the total. No detections means ReID may legitimately make zero requests. Server inference statistics can include other workers' traffic.

Triton runs the model forward pass, while video download, H.264 decoding, image preprocessing, tracking, and result postprocessing remain in the worker. The worker grabs every compressed frame required by the codec but only converts frames selected by `CLASSIFICATION_FPS` into images. Keyframe-only decoding is not used because keyframe cadence is source-dependent and is often too sparse for reliable tracking.

`TRACKER_CONFIG` defaults to `bytetrack.yaml`, which avoids the image-based global-motion compensation used by BoT-SORT and substantially reduces worker CPU. Set it to `botsort.yaml` when camera-motion compensation is required without appearance matching. These two filenames resolve to project-owned presets in `trackers/`, preserving the previous high-confidence threshold (0.5), new-track threshold (0.6), and lost-track buffer (30) after the Ultralytics upgrade. Other filenames are passed through as custom tracker configurations. The deployment default is `CLASSIFICATION_FPS=2`; increasing it improves temporal coverage but proportionally increases frame retrieval, Triton requests, tracking, and postprocessing.

`VIDEO_DECODER=auto` uses FFmpeg NVDEC when a CUDA video device is available and falls back to OpenCV software decoding otherwise. The NVDEC path selects frames on the GPU before transferring BGR images to the worker. The container needs `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` and an `nvidia.com/gpu` allocation. Set `VIDEO_DECODER=nvdec` to fail instead of falling back, or `VIDEO_DECODER=opencv` to force software decoding.

The container starts `WORKER_PROCESSES` independent queue consumers. The Kubernetes configuration uses five CPU-only workers, OpenCV decoding, and remote Triton inference for both detection and appearance embeddings. It does not request a worker GPU. Worker-specific output paths prevent concurrent downloads and generated files from colliding.

### Optional Appearance-Assisted Tracking

Keep the existing detector and enable BoT-SORT appearance matching (ReID) to help maintain IDs through crossings and short occlusions:

```dotenv
TRACKER_REID_ENABLED="True"
TRACKER_REID_BACKEND="triton"
TRITON_REID_URL="http://10.0.1.24:30314/yolo11n_reid"
TRITON_REID_IMAGE_SIZE="224"
TRITON_REID_BATCH_SIZE="16"
TRITON_REID_TIMEOUT="10"
TRACKER_REID_MODEL="yolo11n-cls.pt"
TRACKER_PROXIMITY_THRESH="0.5"
TRACKER_APPEARANCE_THRESH="0.8"
TRACKER_BUFFER="30"
TRACKER_GMC_METHOD="none"
```

ReID is **disabled by default** in the application and Docker image. The Kubernetes manifest explicitly enables remote ReID using the in-cluster URL `http://triton.triton.svc.cluster.local:8000/yolo11n_reid`. Use the NodePort URL above when connecting from outside the cluster. When enabled, these settings select a generated BoT-SORT configuration **instead of `TRACKER_CONFIG`**. When disabled, `TRACKER_CONFIG` remains in control; a custom YAML can still explicitly enable ReID. Restart workers after changing tracking settings.

| Variable | Default | Meaning in the opt-in mode |
| --- | --- | --- |
| `TRACKER_REID_ENABLED` | `False` | Select BoT-SORT with appearance matching; accepts `True` or `False`, case-insensitively. |
| `TRACKER_REID_BACKEND` | `local` | `local` runs the encoder in the worker; `triton` sends object crops to the remote encoder without loading local weights. |
| `TRITON_REID_URL` | empty | Required in remote mode: `http(s)://host:port/model-name`, not a `/v2/models/...` route. |
| `TRITON_REID_IMAGE_SIZE` | `224` | Square input size; must match the deployed embedding model. |
| `TRITON_REID_BATCH_SIZE` | `16` | Maximum crops per request; must not exceed the deployed model's maximum batch size. |
| `TRITON_REID_TIMEOUT` | `10` | Positive connection and network timeout in seconds. Requests are synchronous. |
| `TRACKER_REID_MODEL` | `yolo11n-cls.pt` | Local-mode encoder name or path; ignored in remote mode. `auto` is rejected in the generated local configuration. |
| `TRACKER_PROXIMITY_THRESH` | `0.5` | Minimum predicted-box IoU before appearance can assist a match. Lower values admit larger motion between sampled frames but increase ambiguity. |
| `TRACKER_APPEARANCE_THRESH` | `0.8` | Appearance similarity threshold; higher values make appearance-assisted matches stricter. Motion-based matching remains available. |
| `TRACKER_BUFFER` | `30` | Lost-track lifetime in tracker updates, not original video frames. At approximately 2 sampled FPS, 30 updates represent approximately 15 seconds. A longer buffer can also cause incorrect reconnections. |
| `TRACKER_GMC_METHOD` | `none` | Camera-motion compensation: `none`, `sparseOptFlow`, `orb`, `sift`, or `ecc`. Keep `none` for fixed cameras to avoid that processing cost. |

With `TRACKER_REID_BACKEND=triton`, both neural networks run on the Triton server. The worker performs CPU crop preprocessing, HTTP requests, and BoT-SORT association. Remote failures propagate to the worker's existing message error handling; there is no fallback that downloads or runs local ReID weights. Tracking callbacks persist across frames and are reused when the detector predictor is recreated after a failure.

With `TRACKER_REID_BACKEND=local`, the appearance encoder runs in each worker and uses Ultralytics' automatic device selection. Official weights may be downloaded on first use. Pre-provision local weights for offline/multi-worker use. `yolo11n-cls.pt` provides general classification features, not a specialized person/vehicle identity model; evaluate a suitable encoder for your footage.

This requires the updated dependencies (`ultralytics==8.3.203` and `lap==0.5.12`): rebuild the container or reinstall `requirements.txt` and `requirements-no-deps.txt`. The older pinned Ultralytics version did not implement BoT-SORT ReID. Detector confidence, resolution, frame sampling, and result filtering are not changed by this switch. Named dominant colors from `FIND_DOMINANT_COLORS` remain output metadata and are not used for association.

Appearance is combined with motion/overlap constraints; it does not guarantee recovery through complete occlusion or distinguish visually identical objects. This integration uses the library's feature smoothing, without a custom occlusion-aware feature-update policy. Track and appearance history reset between video messages; this is not cross-recording re-identification.

Validate on representative crossing/occlusion clips using ID switches, missed/recovered tracks, and processing time. The automated tests exercise configuration, appearance-based association with controlled embeddings, real encoder execution with generated weights, ONNX export, resets, and Triton predictor callbacks, without measuring pretrained-model accuracy or contacting a Triton server. Install the export/test-only dependencies in addition to the worker requirements:

```sh
python -m pip install -r requirements-export.txt
python -B -m unittest discover -s tests -v
```

#### Triton Model Deployment

The remote encoder contract is `images`: FP32 `[batch, 3, 224, 224]`, RGB values in `[0, 1]`, and `embeddings`: FP32 `[batch, 256]`. Crops are clipped to the frame, resized directly to a square, and sent in bounded batches. The client validates and L2-normalizes returned embeddings. Do not deploy the unmodified classification output: class probabilities are not appearance embeddings.

Export a dedicated model repository on a machine with the worker and export dependencies installed:

```sh
python -B -m scripts.export_triton_reid --weights yolo11n-cls.pt --repository ./triton-export
```

This exports the pooled classification backbone with a dynamic batch axis and writes `yolo11n_reid/1/model.onnx` and `yolo11n_reid/config.pbtxt`. The model config uses ONNX Runtime on Triton's GPU 0 with a maximum batch size of 16. The exporter numerically compares ONNX and PyTorch outputs for batches 1 and 16 and refuses to overwrite an existing model directory. Export dependencies are not needed in the worker container.

For the current server, SSH access is `gpu1@10.0.1.24`; MicroK8s runs Triton in namespace `triton`. The host directory `/home/gpu1/triton-model-repository` is mounted as `/models`. Stage a complete export outside that directory, then move the new model directory into it using an authorized server account. Triton polls for new models every 60 seconds; no detector restart or replacement is necessary. Root-owned repository writes may require interactive sudo in your SSH session.

`yolo11n_reid` version 1 was installed on this server and verified on 2026-09-17: readiness HTTP 200, GPU instance placement, and a live request returning two finite, normalized 256-dimensional embeddings. Recheck at any time from the workspace:

```sh
python -B -m scripts.check_triton_reid --url http://10.0.1.24:30314/yolo11n_reid
```

The classifier worker rollout is separate from this model deployment. Rebuild/publish the classifier image with these changes, set the image reference in `k8s-deployment.yaml` to that new image, and roll out the worker deployment. The existing `v1.5.5` image reference has not been rebuilt or deployed by this change. Do not apply the manifest to the old image expecting remote ReID support. The new manifest preserves the detector endpoint and thresholds while removing the worker GPU allocation and selecting `VIDEO_DECODER=opencv`.

### Queue Message Reader

The object classification system will automatically check for incoming messages and process them. If there is a queue build-up, it will continue to process media until the queue is empty. This functionality leverages the [`uugai-python-dynamic-queue`](https://pypi.org/project/uugai-python-dynamic-queue/) dependency. More information can be found in the corresponding [GitHub repository](https://github.com/uug-ai/uugai-python-dynamic-queue). Initialization is straightforward, as demonstrated in the code snippet below, which also lists the corresponding .env variables.

```Python
# Initialize a message broker using the python_queue_reader package
rabbitmq = RabbitMQ(
    queue_name = var.QUEUE_NAME,
    target_queue_name = var.TARGET_QUEUE_NAME,
    exchange = var.QUEUE_EXCHANGE,
    host = var.QUEUE_HOST,
    username = var.QUEUE_USERNAME,
    password = var.QUEUE_PASSWORD)

# Receive a message from the queue
message = rabbitmq.receive_message()

# Settle it once handled
rabbitmq.ack_message()        # processed, or cannot be processed at all
rabbitmq.requeue_message()    # failed for a reason that may pass
```

Messages are acknowledged **after** processing, not on receipt. A worker acknowledges a message once it was classified, or when it cannot be processed at all (media missing in Kerberos Vault, unreadable video). When processing raises an error, for example because Triton or Kerberos Vault is unreachable, the worker returns the message to the queue and waits 2, 4, 8, 16, 32 and then 60 seconds after consecutive failures, so an outage does not drain the queue. A worker crash or a dropped connection also returns the message, because RabbitMQ requeues unacknowledged messages when their channel closes. The source queue is a quorum queue, so RabbitMQ counts redeliveries and drops a message that keeps failing after its delivery limit (20 by default since RabbitMQ 4.0).

### Kerberos Vault Integration

The incoming messages provide the necessary information to retrieve media from the Kerberos Vault. The received media can then be easily written to a video file, allowing it to be used as input for the model. Initialization is straightforward, as demonstrated in the code snippet below, which also lists the corresponding .env variables.

```Python
# Initialize Kerberos Vault
kerberos_vault = KerberosVault(
    storage_uri = var.STORAGE_URI,
    storage_access_key = var.STORAGE_ACCESS_KEY,
    storage_secret_key = var.STORAGE_SECRET_KEY,
    signed_urls = var.SIGNED_URLS)

# Retrieve media from the Kerberos Vault, in this case a video-file
resp = kerberos_vault.retrieve_media(
        message = message,
        media_type = 'video',
        media_savepath = var.MEDIA_SAVEPATH)
```

Set `SIGNED_URLS=internal` when the classifier runs in the same cluster as the storage: Vault then signs recording URLs with the storage provider's internal host (needs Vault with `X-Kerberos-Storage-Url-Scope` support, uug-ai/vault#148). The default, `external`, uses the provider's public host.

### Object Classification

The primary focus of this repository is object classification, achieved using YOLO's pretrained classification or segmentation models as described in the 'utilized model' subsection. Based on your preferences, there are configurable parameters that modify the classification process. These parameters are divided into performance-based and application-based categories. The available parameters are listed below:

#### Performance-based .env Variables

`MODEL_NAME`: As discussed in the 'utilized model' section, this parameter allows you to choose a model that balances performance and accuracy according to your needs. For more details, please refer to the earlier section.

`CLASSIFICATION_FPS`: This parameter allows you to adjust the number of frames sent for classification. Lowering the FPS can improve performance by reducing the number of classifications required. However, setting the FPS too low may result in missing fast-moving objects and decreased tracking accuracy.

`MAX_NUMBER_OF_PREDICTIONS`: This feature allows you to set a limit on the number of predictions performed, enabling you to shorten a video if desired. If no limit is needed, set this parameter to a high value.

When the video's last frame falls between two sampled frames, it is classified as well, so tracks still present at the end of the video get a box on the final frame. This extra frame is only added when the sampled frames reach the end of the video within `MAX_NUMBER_OF_PREDICTIONS`; it may exceed that limit by one.

#### Application-based .env Variables

`MIN_DISTANCE`: This parameter defines the minimum distance an object must travel before it is considered 'dynamic.' The distance is calculated as the sum of the distances between centroids for each classified frame. Note that this distance can be affected by shifting bounding boxes, especially for objects that are difficult to detect.

`MIN_STATIC_DISTANCE`: This parameter also defines the minimum distance an object must travel before being marked as dynamic. However, this distance is measured as the Euclidean distance between the centroids of the first and last bounding boxes. While this method is not sensitive to shifting bounding boxes, it may not detect dynamic objects that start and end in the same location.

`MIN_DETECTIONS`: This parameter specifies the minimum number of times an object must be detected before it is saved in the results. This feature is useful for filtering out unwanted sporadic background detections or faulty misclassifications.

`ALLOWED_CLASSIFICATIONS`: This parameter encompasses the classification model's configuration, specifying the classes to be included for detection and those to be excluded. The selection of classes is model-dependent. For the default pretrained YOLOv8 models, an 'id' and 'class' table is provided below.

<table><thead>
  <tr>
    <th>ID</th>
    <th>Class</th>
    <th>ID</th>
    <th>Class</th>
    <th>ID</th>
    <th>Class</th>
    <th>ID</th>
    <th>Class</th>
    <th>ID</th>
    <th>Class</th>
  </tr></thead>
<tbody>
  <tr>
    <td>0</td>
    <td>person</td>
    <td>16</td>
    <td>dog</td>
    <td>32</td>
    <td>sports ball</td>
    <td>48</td>
    <td>sandwich</td>
    <td>64</td>
    <td>mouse</td>
  </tr>
  <tr>
    <td>1</td>
    <td>bicycle</td>
    <td>17</td>
    <td>horse</td>
    <td>33</td>
    <td>kite</td>
    <td>49</td>
    <td>orange</td>
    <td>65</td>
    <td>remote</td>
  </tr>
  <tr>
    <td>2</td>
    <td>car</td>
    <td>18</td>
    <td>sheep</td>
    <td>34</td>
    <td>baseball bat</td>
    <td>50</td>
    <td>broccoli</td>
    <td>66</td>
    <td>keyboard</td>
  </tr>
  <tr>
    <td>3</td>
    <td>motorcycle</td>
    <td>19</td>
    <td>cow</td>
    <td>35</td>
    <td>baseball glove</td>
    <td>51</td>
    <td>carrot</td>
    <td>67</td>
    <td>cell phone</td>
  </tr>
  <tr>
    <td>4</td>
    <td>airplane</td>
    <td>20</td>
    <td>elephant</td>
    <td>36</td>
    <td>skateboard</td>
    <td>52</td>
    <td>hot dog</td>
    <td>68</td>
    <td>microwave</td>
  </tr>
  <tr>
    <td>5</td>
    <td>bus</td>
    <td>21</td>
    <td>bear</td>
    <td>37</td>
    <td>surfboard</td>
    <td>53</td>
    <td>pizza</td>
    <td>69</td>
    <td>oven</td>
  </tr>
  <tr>
    <td>6</td>
    <td>train</td>
    <td>22</td>
    <td>zebra</td>
    <td>38</td>
    <td>tennis racket</td>
    <td>54</td>
    <td>donut</td>
    <td>70</td>
    <td>toaster</td>
  </tr>
  <tr>
    <td>7</td>
    <td>truck</td>
    <td>23</td>
    <td>giraffe</td>
    <td>39</td>
    <td>bottle</td>
    <td>55</td>
    <td>cake</td>
    <td>71</td>
    <td>sink</td>
  </tr>
  <tr>
    <td>8</td>
    <td>boat</td>
    <td>24</td>
    <td>backpack</td>
    <td>40</td>
    <td>wine glass</td>
    <td>56</td>
    <td>chair</td>
    <td>72</td>
    <td>refrigerator</td>
  </tr>
  <tr>
    <td>9</td>
    <td>traffic light</td>
    <td>25</td>
    <td>umbrella</td>
    <td>41</td>
    <td>cup</td>
    <td>57</td>
    <td>couch</td>
    <td>73</td>
    <td>book</td>
  </tr>
  <tr>
    <td>10</td>
    <td>fire hydrant</td>
    <td>26</td>
    <td>handbag</td>
    <td>42</td>
    <td>fork</td>
    <td>58</td>
    <td>potted plant</td>
    <td>74</td>
    <td>clock</td>
  </tr>
  <tr>
    <td>11</td>
    <td>stop sign</td>
    <td>27</td>
    <td>tie</td>
    <td>43</td>
    <td>knife</td>
    <td>59</td>
    <td>bed</td>
    <td>75</td>
    <td>vase</td>
  </tr>
  <tr>
    <td>12</td>
    <td>parking meter</td>
    <td>28</td>
    <td>suitcase</td>
    <td>44</td>
    <td>spoon</td>
    <td>60</td>
    <td>dining table</td>
    <td>76</td>
    <td>scissors</td>
  </tr>
  <tr>
    <td>13</td>
    <td>bench</td>
    <td>29</td>
    <td>frisbee</td>
    <td>45</td>
    <td>bowl</td>
    <td>61</td>
    <td>toilet</td>
    <td>77</td>
    <td>teddy bear</td>
  </tr>
  <tr>
    <td>14</td>
    <td>bird</td>
    <td>30</td>
    <td>skis</td>
    <td>46</td>
    <td>banana</td>
    <td>62</td>
    <td>tv</td>
    <td>78</td>
    <td>hair drier</td>
  </tr>
  <tr>
    <td>15</td>
    <td>cat</td>
    <td>31</td>
    <td>snowboard</td>
    <td>47</td>
    <td>apple</td>
    <td>63</td>
    <td>laptop</td>
    <td>79</td>
    <td>toothbrush</td>
  </tr>
</tbody></table>

In most standard use-cases, the `ALLOWED_CLASSIFICATIONS` parameter would conform to the following format:

```.env
ALLOWED_CLASSIFICATIONS = "0, 1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 28"
```

### Objects's Main Color Calculation

The `FIND_DOMINANT_COLORS` environment variable enables the calculation of the main colors of detected objects. This feature uses the [`uugai-python-color-prediction`](https://pypi.org/project/uugai-python-color-prediction/) dependency to determine the primary colors. More information about its functionality and available parameters can be found in the corresponding [`GitHub repository`](https://github.com/uug-ai/uugai-python-color-prediction). The main colors are saved in BGR and HLS formats, and they are also mapped to a string using a slightly customized version of the HSL-79 color naming system. Additional details about this color naming system can be found [here](https://www.chilliant.com/colournames.html).

The choice between a **classification** or **segmentation** model significantly impacts the performance of the main color calculation. For **classification models**, the color calculation includes everything inside the bounding box. This object can be cropped using a feature in the [`uugai-python-color-prediction`](https://pypi.org/project/uugai-python-color-prediction/) dependency. However, this method does not support off-centered objects or overlapping bounding boxes. **Segmentation models**, on the other hand, provide the necessary mask to isolate the object from the background and exclude any overlapping objects, with only a slight decrease in performance. Depending on the video quality, downsampling can be adjusted within the function call.

The `COLOR_PREDICTION_INTERVAL` environment variable allows you to adjust the interval for color prediction. Setting this variable to 1 means that the dominant colors are calculated for every frame, ensuring high accuracy. Higher integer values reduce the frequency of dominant color calculations, which increases efficiency but may decrease accuracy.

Additionally, the `MIN_CLUSTERS` and `MAX_CLUSTERS` environment variables allow you to adjust the number of dominant colors to be found. For example, setting `MIN_CLUSTERS` to 1 and `MAX_CLUSTERS` to 8 enables the function to find the optimal number of clusters using the inertias of KMeans clustering, along with an elbow point finder to identify the best fit. This method is the most accurate but requires calculating many clusters for each object.

Alternatively, setting `MIN_CLUSTERS` and `MAX_CLUSTERS` to the same value dictates the exact number of dominant colors to calculate. For example, setting both to 3 will find exactly 3 main clusters. This approach is more performant but may be less accurate if the actual number of dominant colors differs from the specified value.

### Several Other Features

Multiple additional features are available, each tailored to specific use-case scenarios. These encompass various **verbose** and **saving** functionalities.

#### Plotting

In accordance with various use-case scenarios, the annotated frame can be visually represented through plotting. This functionality can be modified by adjusting the environment variable `PLOT`. In situations where visual representation is unnecessary, such as when solely focusing on retrieving data without graphical output, this variable can be set to false as follows: `PLOT = "False"`.

The annotated frame displays the bounding boxes of detected objects, along with their primary colors when color detection is activated. These bounding boxes are color-coded: green for dynamic objects and red for static ones. Additionally, their trajectories are plotted, accompanied by their class and confidence score.

- #### Save Annotated Video

  Another option is to save the annotated video. This can be achieved by configuring the environment variable `SAVE_VIDEO` to `"True"`. Additionally, the save path for the video can be specified using `OUTPUT_MEDIA_SAVEPATH = "path/to/your/output_video.mp4"`.

- #### Bounding Box Static Trajectory Frame
  An alternative option is to generate an image containing all bounding boxes and trajectories. This process involves utilizing the initial frame of the video to draw the first bounding box of the object and its respective trajectory. However, this feature is contingent upon the minimum detection criteria specified by the `MIN_DETECTIONS` parameter. Additionally, it provides insights into whether an object remained static or dynamic throughout the video duration.

The generation of this image can be enabled by setting the environment variable `CREATE_BBOX_FRAME` to `"True"`. Moreover, you can specify whether to save the bounding box frame and its save path using `SAVE_BBOX_FRAME = "True"` and `BBOX_FRAME_SAVEPATH = "path/to/your/output_bbox.jpg"`, respectively.

<p align="center"><img src="assets/images/bbox_example.jpg" width="800"></p>

#### Return JSON-Object Creation

This parameter is typically left enabled; however, there is an option to refrain from creating a JSON data object containing all the classification data. If this repository is solely used for performing visual inspection without any subsequent post-processing, the creation of the JSON-object can be disabled using `CREATE_RETURN_JSON = "False"`. Furthermore, you can customize the save path and decide whether to save this object by adjusting `SAVE_RETURN_JSON = "True"` and `RETURN_JSON_SAVEPATH = "path/to/your/json.json"`. The JSON-object is structered as follows:

```
{
"operation": "classify",
"data": {
    "objectCount": int,
    "properties": [str],
    "details": [
        {
        "id": int,
        "classified": str,
        "distance": float,
        "staticDistance": float,
        "isStatic": bool,
        "frameWidth": int,
        "frameHeight": int,
        "frame": int,
        "frames": [int]
        "occurence": int,
        "traject": [[float]],
        "trajectCentroids": [[float]],
        "colorsBGR": [[[int]]],
        "colorsHLS": [[[int]]],
        "colorsStr": [[str]],
        "colorStr": [[str, int]
        "valid": true,
        "w": 0,
        "x": 0,
        "y": 0
        }

        ...
]}}
```

#### Time Verbose and Logging

The final two environment variables influence the verbosity options and are split into two categories: `TIME_VERBOSE` and `LOGGING`.

The `LOGGING` environment variable controls the output messages depending on the application's usage. The output can be one of the following:

- If no message is received from RabbitMQ:

```
1) Receiving message from RabbitMQ
No message received, waiting for 3 seconds
...
```

- If messages are being processed:

```
1) Receiving message from RabbitMQ
2) Retrieving media from Kerberos Vault
3) Using device: cpu
4) Opening video file: data/input/in_video.mp4
5) Classifying frames
6) Annotating bbox frame
7) Creating ReturnJSON object
         - 14 objects where detected. Of which 11 objects where detected more than 5 times.
         ... (optional time verbose output)
8) Releasing video writer and closing video capture
```

The `TIME_VERBOSE` environment variable includes extra time-related verbosity options, adding the following lines to the output:

```
- Classification took: 20.4 seconds, @ 5 fps.
        - 2.05s for preprocessing and initialisation
        - 18.35s for processing of which:
                - 12.48s for class prediction
                - 1.31s for color prediction
                - 4.56s for other processing
        - 0.0s for postprocessing
- Original video: 29.7 seconds, @ 25.0 fps @ 1280x720. File size of 1.2 MB
```

## License

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0-only).

It uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (`ultralytics` package, YOLOv8/YOLO26 weights), which Ultralytics distributes under AGPL-3.0; this worker is therefore distributed under the same license. If you modify this worker and let users interact with it over a network, AGPL-3.0 section 13 requires you to offer them the corresponding source of your modified version.

### A standalone, optional service

This worker is a standalone, optional add-on to Kerberos Hub. It runs as its own process and only exchanges messages with the rest of the platform over RabbitMQ (and fetches media over HTTP). No other Kerberos Hub component contains or imports Ultralytics code or YOLO weights; Ultralytics is only present if you deploy this worker (and the YOLO models of the [`triton`](https://github.com/uug-ai/triton) bundle it can use for remote inference). The AGPL-3.0 applies to this worker, not to the services it communicates with.

### Running the public image

Released images are public at `ghcr.io/uug-ai/hub-pipeline-classifier:<tag>`, and each one is built from the matching public git tag in this repository. Running an unmodified image means running exactly that published AGPL-3.0 source. Configuring it through environment variables is not a modification. If you change the code or build a derived image, the AGPL-3.0 obligations apply to your version.

Release images are signed with [Sigstore cosign](https://docs.sigstore.dev/) by this repository's release workflow. Pin the image by digest and verify the signature to show that you run the unmodified published build:

```bash
cosign verify \
  --certificate-identity-regexp '^https://github\.com/uug-ai/workflows/\.github/workflows/release-create\.yml@' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-github-workflow-repository uug-ai/hub-pipeline-classifier \
  ghcr.io/uug-ai/hub-pipeline-classifier@sha256:<digest>
```

Corresponding source: image `<tag>` is built from git tag `<tag>` in this repository, and the signature certificate records the exact source commit. The image also contains the Ultralytics source it uses (`/usr/src/ultralytics`); the YOLO weights come from [ultralytics/assets](https://github.com/ultralytics/assets). Third-party notices are in [NOTICE](NOTICE). The worker prints its license and source location when it starts.

### CPU-only image

Workers that use Triton for inference (`INFERENCE_BACKEND=triton`) do not need the CUDA libraries that come with PyTorch. Build a smaller image without them:

```bash
docker build --build-arg TORCH_VARIANT=cpu -t hub-pipeline-classifier:cpu .
```

Releases publish it as `ghcr.io/uug-ai/hub-pipeline-classifier:<tag>-cpu`, signed like the default image. Keep the default image for local GPU inference.

### Earlier releases

All earlier tags of this repository and all images published before this license file was added are also licensed under AGPL-3.0-only.

### No warranty, not part of the Kerberos Hub product license

This worker is provided under the AGPL-3.0, "as is" and without warranty (AGPL-3.0 sections 15 and 16). It is not part of the commercially licensed Kerberos Hub product, and that product's license does not cover it. Support, warranties or other commitments for this worker only apply when agreed separately in writing.

Ultralytics also offers an [Enterprise License](https://www.ultralytics.com/license) for use outside the AGPL-3.0.

## Contributors

This project exists thanks to all the people who contribute.

<a href="https://github.com/uug-ai/hub-pipeline-classifier/agent/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=uug-ai/hub-pipeline-classifier" />
</a>
