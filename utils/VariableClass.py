import os
from dotenv import load_dotenv



class VariableClass:
    """This class is used to store all the environment variables in a single class. This is done to make it easier to access the variables in the code.
    
    """

    def __init__(self):
        """This function is used to load all the environment variables and store them in the class.

        """
        
        # Environment variables
        load_dotenv()

        # Model parameters
        self.MODEL_NAME = os.getenv("MODEL_NAME")
        self.INFERENCE_BACKEND = os.getenv("INFERENCE_BACKEND", "local").strip().lower()
        self.TRITON_MODEL_URL = os.getenv("TRITON_MODEL_URL")
        self.TRITON_MODEL_TASK = os.getenv("TRITON_MODEL_TASK", "segment").strip().lower()
        self.TRITON_DATA_CONFIG = os.getenv("TRITON_DATA_CONFIG", "coco.yaml").strip()
        self.INFERENCE_IMAGE_SIZE = int(os.getenv("INFERENCE_IMAGE_SIZE", "640"))
        self.TRACKER_CONFIG = os.getenv("TRACKER_CONFIG", "bytetrack.yaml").strip()
        tracker_reid_enabled = os.getenv("TRACKER_REID_ENABLED", "False").strip().lower()
        if tracker_reid_enabled not in {'true', 'false'}:
            raise ValueError('TRACKER_REID_ENABLED must be True or False')
        self.TRACKER_REID_ENABLED = tracker_reid_enabled == 'true'
        self.TRACKER_REID_BACKEND = os.getenv("TRACKER_REID_BACKEND", "local").strip().lower()
        if self.TRACKER_REID_BACKEND not in {'local', 'triton'}:
            raise ValueError('TRACKER_REID_BACKEND must be local or triton')
        self.TRITON_REID_URL = os.getenv("TRITON_REID_URL", "").strip()
        self.TRITON_REID_IMAGE_SIZE = int(os.getenv("TRITON_REID_IMAGE_SIZE", "224"))
        self.TRITON_REID_BATCH_SIZE = int(os.getenv("TRITON_REID_BATCH_SIZE", "16"))
        self.TRITON_REID_TIMEOUT = float(os.getenv("TRITON_REID_TIMEOUT", "10"))
        self.TRACKER_REID_MODEL = os.getenv("TRACKER_REID_MODEL", "yolo11n-cls.pt").strip()
        self.TRACKER_PROXIMITY_THRESH = float(os.getenv("TRACKER_PROXIMITY_THRESH", "0.5"))
        self.TRACKER_APPEARANCE_THRESH = float(os.getenv("TRACKER_APPEARANCE_THRESH", "0.8"))
        self.TRACKER_BUFFER = int(os.getenv("TRACKER_BUFFER", "30"))
        self.TRACKER_GMC_METHOD = os.getenv("TRACKER_GMC_METHOD", "none").strip()
        self.VIDEO_DECODER = os.getenv("VIDEO_DECODER", "auto").strip().lower()
        self.CPU_THREADS = int(os.getenv("CPU_THREADS", "1"))
        self.MEDIA_SAVEPATH = os.getenv("MEDIA_SAVEPATH")

        # Queue parameters
        self.QUEUE_NAME = os.getenv("QUEUE_NAME")
        self.TARGET_QUEUE_NAME = os.getenv("TARGET_QUEUE_NAME")
        self.QUEUE_EXCHANGE = os.getenv("QUEUE_EXCHANGE")
        self.QUEUE_HOST = os.getenv("QUEUE_HOST")
        self.QUEUE_USERNAME = os.getenv("QUEUE_USERNAME")
        self.QUEUE_PASSWORD = os.getenv("QUEUE_PASSWORD")

        # Kerberos Vault parameters
        self.STORAGE_URI = os.getenv("STORAGE_URI")
        self.STORAGE_ACCESS_KEY = os.getenv("STORAGE_ACCESS_KEY")
        self.STORAGE_SECRET_KEY = os.getenv("STORAGE_SECRET_KEY")
        # "internal": ask Vault for signed URLs on the storage's internal host
        # (classifier runs in the same cluster as the storage). "external"
        # (default): the public host.
        self.SIGNED_URLS = os.getenv("SIGNED_URLS", "external").strip().lower()

        # Feature parameters
        # The == "True" is used to convert the string to a boolean.
        self.PLOT = os.getenv("PLOT") == "True"

        self.TIME_VERBOSE = os.getenv("TIME_VERBOSE") == "True"

        self.LOGGING = os.getenv("LOGGING") == "True"

        self.CREATE_BBOX_FRAME = os.getenv("CREATE_BBOX_FRAME") == "True"
        self.SAVE_BBOX_FRAME = os.getenv("SAVE_BBOX_FRAME") == "True"
        self.BBOX_FRAME_SAVEPATH = os.getenv("BBOX_FRAME_SAVEPATH")
        if self.SAVE_BBOX_FRAME:
            self.CREATE_BBOX_FRAME = True

        self.CREATE_RETURN_JSON = os.getenv("CREATE_RETURN_JSON") == "True"
        self.SAVE_RETURN_JSON = os.getenv("SAVE_RETURN_JSON") == "True"
        self.RETURN_JSON_SAVEPATH = os.getenv("RETURN_JSON_SAVEPATH")
        if self.SAVE_RETURN_JSON:
            self.CREATE_RETURN_JSON = True

        self.SAVE_VIDEO = os.getenv("SAVE_VIDEO") == "True"
        self.OUTPUT_MEDIA_SAVEPATH = os.getenv("OUTPUT_MEDIA_SAVEPATH")

        self.FIND_DOMINANT_COLORS = os.getenv("FIND_DOMINANT_COLORS") == "True"
        self.COLOR_PREDICTION_INTERVAL = int(os.getenv("COLOR_PREDICTION_INTERVAL"))
        self.MIN_CLUSTERS = int(os.getenv("MIN_CLUSTERS"))
        self.MAX_CLUSTERS = int(os.getenv("MAX_CLUSTERS"))

        # Classification parameters
        self.CLASSIFICATION_FPS = int(os.getenv("CLASSIFICATION_FPS"))
        self.CLASSIFICATION_THRESHOLD = float(os.getenv("CLASSIFICATION_THRESHOLD"))
        self.MAX_NUMBER_OF_PREDICTIONS = int(os.getenv("MAX_NUMBER_OF_PREDICTIONS"))
        self.MIN_DISTANCE = int(os.getenv("MIN_DISTANCE"))
        self.MIN_STATIC_DISTANCE = int(os.getenv("MIN_DISTANCE"))
        self.MIN_DETECTIONS = int(os.getenv("MIN_DETECTIONS"))
        ALLOWED_CLASSIFICATIONS_STR = os.getenv("ALLOWED_CLASSIFICATIONS")
        self.ALLOWED_CLASSIFICATIONS = [int(item.strip()) for item in ALLOWED_CLASSIFICATIONS_STR.split(',')]
        TRANSLATED_CLASSIFICATIONS_STR = os.getenv("ALLOWED_CLASSIFICATIONS")
        self.TRANSLATED_CLASSIFICATIONS = [item.strip() for item in TRANSLATED_CLASSIFICATIONS_STR.split(',')]