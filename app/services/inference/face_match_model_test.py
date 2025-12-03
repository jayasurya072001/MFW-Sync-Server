import io
import math
import logging
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from Screenshot_Model_test import load_screenshot_model, test_screenshot_url
from ProfilePicture_Model_test import load_profile_model, test_profile_url
from typing import Callable, Dict, List, Optional, Tuple
from properties import *
import threading

import boto3
import cv2
import numpy as np
import insightface
import mediapipe as mp
from io import BytesIO
from PIL import Image




# ---------- CONFIG ----------
MAX_THREADS = 4
ALLOWED_USERS = ["910","916"]
FACE_EMBEDDING_MATCH_THRESHOLD = 0.40   # cosine similarity threshold for insightface embeddings (tune)[higher similarity means a better match][0.3 – 0.5 → very loose (many false positives), 0.6 – 0.7 → good balance, 0.8+ → strict, only near-identical faces]
AWS_FACE_SIMILARITY_THRESHOLD = 80.0    # AWS Rekognition similarity threshold (percentage)
REGION_NAME = "us-east-1"               # change as required

_profile_predictor_lock = threading.Lock()
profile_predictor = None
profile_predictor_loaded = False

_screenshot_predictor_lock = threading.Lock()
screenshot_predictor = None
screenshot_predictor_loaded = False

# AWS client (ensure AWS keys provided in env or via boto3 config)
rek_client = boto3.client('rekognition', region_name=REGION_NAME, aws_access_key_id=AWS_ACCESS_KEY_ID,
                          aws_secret_access_key=AWS_SECRET_ACCESS_KEY)

# ---------- LOGGING ----------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("FaceMatchEngine")


# ---------- HELPERS ----------

def get_top_prediction(sorted_class_prob_dict, threshold=0.5):
    if not sorted_class_prob_dict:
        return None, 0.0
    top_class, top_score = next(iter(sorted_class_prob_dict.items()))
    if top_score >= threshold:
        return top_class, top_score
    return None, top_score

def is_valid_label(user_id, predicted_label, client_config_json):
    parent_labels = set()
    child_labels = set()

    try:
        # Prefer config for user_id, else fall back to default
        config = next(
            (c for c in client_config_json if c['customerId'] == user_id),
            next((c for c in client_config_json if c['customerId'] == "default"), None)
        )

        if config and predicted_label in config['categories']:
            parent_labels.add(config['categories'][predicted_label])
            child_labels.add(predicted_label)
            print(f"Parent Labels : {parent_labels} and Child Labels : {child_labels}")
            return parent_labels

    except Exception as e:
        print(f"[Label Validation Error] {e}")
    
    return False


# def load_image_from_location(image_location: str) -> Optional[np.ndarray]:
#     """
#     Load an image from a URL or local path as BGR numpy array (OpenCV format).
#     Returns None if loading fails.
#     """
#     try:
#         parsed = urllib.parse.urlparse(image_location)
#         if parsed.scheme and parsed.scheme.startswith("http"):
#             with urllib.request.urlopen(image_location, timeout=10) as resp:
#                 data = resp.read()
#             arr = np.frombuffer(data, dtype=np.uint8)
#             img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
#         else:
#             img = cv2.imread(image_location)
#         if img is None:
#             logger.warning("Failed to load image or decode from: %s", image_location)
#         return img
#     except Exception as e:
#         logger.exception("Exception loading image %s: %s", image_location, e)
#         return None

def load_image_from_location(image_location: str) -> Optional[np.ndarray]:
    """
    Load an image from a URL or local path as BGR numpy array (OpenCV format).
    Returns None if loading fails.
    """
    try:
        parsed = urllib.parse.urlparse(image_location)
        if parsed.scheme and parsed.scheme.startswith("http"):
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                )
            }
            req = urllib.request.Request(image_location, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = resp.read()
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(image_location)

        if img is None:
            logger.warning("Failed to load image or decode from: %s", image_location)
        return img

    except Exception as e:
        logger.exception("Exception loading image %s: %s", image_location, e)
        return None


def get_image_bytes_for_aws(img_bgr: np.ndarray) -> bytes:
    """
    Convert a BGR image numpy array to JPEG bytes (suitable for AWS Rekognition).
    """
    _, buf = cv2.imencode('.jpg', img_bgr)
    return buf.tobytes()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two 1-D numpy arrays.
    """
    if a is None or b is None:
        return 0.0
    # ensure 1D float arrays
    a = a.astype(np.float32).ravel()
    b = b.astype(np.float32).ravel()
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


# ---------- INSIGHTFACE EMBEDDING WRAPPER ----------
class InsightFaceEmbedder:
    def __init__(self, model_name: str = "buffalo_l", providers: List[str] = ["CPUExecutionProvider"], det_size=(640, 640)):
        logger.info("Initializing InsightFace FaceAnalysis model (%s).", model_name)
        self.fa = insightface.app.FaceAnalysis(name=model_name, providers=providers)
        # ctx_id=-1 uses CPU; if you want GPU set ctx_id appropriately
        self.fa.prepare(ctx_id=-1, det_size=det_size)
        logger.info("InsightFace ready.")

    def extract_embedding(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Return embedding numpy vector or None if no valid face found.
        """
        try:
            if img_bgr is None:
                return None
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            faces = self.fa.get(img_rgb)
            if not faces:
                return None
            # choose largest face
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            emb = getattr(face, "embedding", None)
            if emb is None or len(emb) < 50:
                # invalid embedding
                return None
            return np.array(emb, dtype=np.float32)
        except Exception:
            logger.exception("InsightFace embedding extraction failed.")
            return None


# ---------- AWS Rekognition wrapper ----------
def aws_compare_faces_bytes(source_bytes: bytes, target_bytes: bytes, threshold: float = AWS_FACE_SIMILARITY_THRESHOLD) -> bool:
    """
    Use AWS Rekognition compare_faces to determine if any matched faces exceed threshold.
    Returns True if Rekognition considers it a match.
    """
    try:
        resp = rek_client.compare_faces(
            SimilarityThreshold=threshold,
            SourceImage={"Bytes": source_bytes},
            TargetImage={"Bytes": target_bytes},
        )
        matches = resp.get("FaceMatches", [])
        for m in matches:
            sim = m.get("Similarity", 0.0)
            logger.debug("AWS Rekognition similarity: %.2f", sim)
            if sim >= threshold:
                return True
        return False
    except Exception:
        logger.exception("AWS Rekognition compare_faces failed.")
        # Fail-open: if AWS errors, treat as no match (safe behavior) — adjust if you want otherwise
        return False


# ---------- PROFILE CHECK INTERFACE ----------
# We will accept a user-provided callable for profile classification:
# profile_checker(url: str) -> Tuple[str(label), float(score)]
# Label examples: "Valid Profile", "Semi Valid Profile", "Not Valid Profile", etc.
# If you already have test_profile_url(profile_predictor, url) -> dict, wrap it into this callable.


# ---------- MAIN ENGINE ----------
class FaceMatchEngine:
    def __init__(
        self,
        embedder: InsightFaceEmbedder,
        profile_checker: Optional[Callable[[str], Tuple[Optional[str], float]]] = None,
        screenshot_checker: Optional[Callable[[str], Tuple[Optional[str], float]]] = None,
        max_threads: int = MAX_THREADS,
        emb_match_threshold: float = FACE_EMBEDDING_MATCH_THRESHOLD,
        aws_threshold: float = AWS_FACE_SIMILARITY_THRESHOLD,
        do_users_profile_screenshot = ALLOWED_USERS,
    ):
        self.embedder = embedder
        self.profile_checker = profile_checker
        self.screenshot_checker = screenshot_checker
        self.max_threads = max_threads
        self.emb_match_threshold = emb_match_threshold
        self.aws_threshold = aws_threshold
        self.do_users_profile_screenshot = do_users_profile_screenshot
        self.mp_hands = mp.solutions.hands

    def _extract_embeddings_parallel(self, urls: List[str]) -> Dict[str, Optional[np.ndarray]]:
        """Return map url -> embedding or None (parallel)."""
        results = {}
        with ThreadPoolExecutor(max_workers=self.max_threads) as ex:
            future_map = {ex.submit(self._safe_extract, url): url for url in urls}
            for fut in as_completed(future_map):
                url = future_map[fut]
                emb = fut.result()
                results[url] = emb
                logger.info("Embedding extracted for %s: %s", url, "Yes" if emb is not None else "No")
        return results

    def _safe_extract(self, url: str) -> Optional[np.ndarray]:
        img = load_image_from_location(url)
        if img is None:
            return None
        return self.embedder.extract_embedding(img)


    def _profile_checks_parallel(self, urls):
        """
        Run profile checker callable in parallel. If no profile_checker provided,
        return (None, 0.0) for each url.
        """
        if self.profile_checker is None:
            return {u: (None, 0.0) for u in urls}

        results = {}
        with ThreadPoolExecutor(max_workers=self.max_threads) as ex:
            future_map = {ex.submit(self._safe_profile_check, url): url for url in urls}
            for fut in as_completed(future_map):
                url = future_map[fut]
                lbl, score = fut.result()
                results[url] = (lbl, score)
                logger.info("Profile check for %s -> %s (%.3f)", url, lbl, score)
        return results

    def _safe_profile_check(self, url):
        try:
            res = self.profile_checker(url)
            if isinstance(res, tuple) and len(res) >= 2:
                return res[0], float(res[1])
            if isinstance(res, dict):
                return res.get("label"), float(res.get("score", 0.0))
            return None, 0.0
        except Exception:
            logger.exception("Profile check failed for %s", url)
            return None, 0.0
        
    def _screenshot_checks_parallel(self, urls):
        """
        Run screenshot checker callable in parallel. If no screenshot_checker provided,
        return (None, 0.0) for each url.
        """
        if self.screenshot_checker is None:
            return {u: (None, 0.0) for u in urls}

        results = {}
        with ThreadPoolExecutor(max_workers=self.max_threads) as ex:
            future_map = {ex.submit(self._safe_screenshot_check, url): url for url in urls}
            for fut in as_completed(future_map):
                url = future_map[fut]
                lbl, score = fut.result()
                results[url] = (lbl, score)
                logger.info("screenshot check for %s -> %s (%.3f)", url, lbl, score)
        return results

    def _safe_screenshot_check(self, url):
        try:
            res = self.screenshot_checker(url)
            if isinstance(res, tuple) and len(res) >= 2:
                return res[0], float(res[1])
            if isinstance(res, dict):
                return res.get("label"), float(res.get("score", 0.0))
            return None, 0.0
        except Exception:
            logger.exception("screenshot check failed for %s", url)
            return None, 0.0



    def _insightface_match_map(self, input_emb: np.ndarray, ref_emb_map: Dict[str, Optional[np.ndarray]]) -> Dict[str, float]:
        """
        For each reference embedding available, compute cosine similarity with input.
        Return dict url -> similarity (only for refs with embedding).
        """
        matches = {}
        for url, emb in ref_emb_map.items():
            if emb is None:
                continue
            sim = cosine_similarity(input_emb, emb)
            matches[url] = sim
            logger.info("Embedding similarity %s -> %.4f", url, sim)
        return matches
    
    def load_image_from_url(self, url):
        response = requests.get(url)
        img = Image.open(BytesIO(response.content)).convert("RGB")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def finger_extended(self, landmarks, mcp_idx, pip_idx, tip_idx):
        """
        Robust check if finger is extended:
        - Use vectors MCP->PIP and PIP->TIP
        - Finger is extended if angle between them is small
        """
        mcp = np.array([landmarks[mcp_idx].x, landmarks[mcp_idx].y])
        pip = np.array([landmarks[pip_idx].x, landmarks[pip_idx].y])
        tip = np.array([landmarks[tip_idx].x, landmarks[tip_idx].y])
        
        vec1 = pip - mcp
        vec2 = tip - pip
        
        # Normalize
        vec1 /= np.linalg.norm(vec1)
        vec2 /= np.linalg.norm(vec2)
        
        # Angle between vectors
        angle = np.arccos(np.clip(np.dot(vec1, vec2), -1.0, 1.0))
        
        # Extended if angle is small (≈ straight)
        return angle < np.pi / 6  # 30 degrees threshold

    def is_peace_sign(self, landmarks):
        """
        Check for peace sign (robust to rotation)
        """
        # Fingers: [MCP, PIP, TIP]
        index_up = self.finger_extended(landmarks, 5, 6, 8)
        middle_up = self.finger_extended(landmarks, 9, 10, 12)
        ring_up = self.finger_extended(landmarks, 13, 14, 16)
        pinky_up = self.finger_extended(landmarks, 17, 18, 20)

        return index_up and middle_up and not (ring_up or pinky_up)

    def detect_peace_sign(self, image_url):
        image = self.load_image_from_url(image_url)
        with self.mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5) as hands:
            results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            if not results.multi_hand_landmarks:
                return False

            for hand_landmarks in results.multi_hand_landmarks:
                if self.is_peace_sign(hand_landmarks.landmark):
                    return True

            return False

    def run(self, user_id: str, input_url: str, reference_urls: List[str]) -> Tuple[bool, Dict]:
        details = {
            "input_url": input_url,
            "reference_urls": reference_urls,
            "steps": [],
        }

        # Check if this user should go through profile + screenshot validation
        run_profile_screenshot = user_id in self.do_users_profile_screenshot

        # if run_profile_screenshot:
        # ---- Step 1: Profile checks ----
        all_urls = [input_url] + reference_urls
        profile_results = self._profile_checks_parallel(all_urls)
        # profile_results = self._profile_checks_parallel([input_url])

        #Input normalization
        input_profile_label, input_profile_score = profile_results.get(input_url, (None, 0.0))
        valid_input_labels = is_valid_label(user_id, input_profile_label, profile_picture_client_config)
        input_profile_label = next(iter(valid_input_labels)) if valid_input_labels else None

        # References normalization
        ref_profile = {}
        for u in reference_urls:
            lbl, _ = profile_results.get(u, (None, 0.0))
            valid_labels = is_valid_label(user_id, lbl, profile_picture_client_config)
            ref_profile[u] = next(iter(valid_labels)) if valid_labels else None

        details["profile"] = {
            "input": (input_profile_label, input_profile_score),
            "references": ref_profile,
        }

        # Rule 1: If input is Semi Valid -> PASS
        if input_profile_label and "Semi Valid" in str(input_profile_label):
            details["steps"].append("Input is Semi Valid profile -> PASS")
            return True, STATUS_CODES[903], "903", {}

        # Rule 2: If input not Semi Valid and all references Semi Valid -> PASS
        if (input_profile_label is None or "Semi Valid" not in str(input_profile_label)):
            refs_non_none = [p for p in ref_profile.values() if p is not None]
            if refs_non_none and all("Semi Valid" in p for p in refs_non_none):
                details["steps"].append("Input not semi-valid, all references Semi Valid -> PASS")
                return True, STATUS_CODES[904], "904", {}

        # Rule 3: Restrict candidate refs to non-semi-valid ones if any
        candidate_refs = reference_urls.copy()
        if (input_profile_label is None or "Semi Valid" not in str(input_profile_label)):
            not_semi_refs = [u for u, p in ref_profile.items() if p is not None and "Semi Valid" not in str(p)]
            if not_semi_refs:
                details["steps"].append(f"Input not semi-valid; narrowing to {len(not_semi_refs)} non-Semi Valid refs")
                candidate_refs = not_semi_refs
        else:
            details["steps"].append(f"Skipping profile/screenshot validation for user {user_id}")   

        # candidate_refs = reference_urls.copy()

        # Step 2: AWS Rekognition check
        input_img = load_image_from_location(input_url)
        if input_img is None:
            details["steps"].append("Unable to load input image for AWS Rekognition -> PASS")
            return True, STATUS_CODES[906], "906", {}

        source_bytes = get_image_bytes_for_aws(input_img)

        aws_results = {}
        with ThreadPoolExecutor(max_workers=self.max_threads) as ex:
            futs = {}
            for ref in candidate_refs:
                ref_img = load_image_from_location(ref)
                if ref_img is None:
                    aws_results[ref] = False
                    continue
                target_bytes = get_image_bytes_for_aws(ref_img)
                fut = ex.submit(aws_compare_faces_bytes, source_bytes, target_bytes, self.aws_threshold)
                futs[fut] = ref
            for fut in as_completed(futs):
                ref = futs[fut]
                try:
                    aws_match = fut.result()
                    aws_results[ref] = aws_match
                except Exception:
                    aws_results[ref] = False

        details["aws_results"] = aws_results

        # If AWS finds any match → Screenshot check
        any_aws_match = any(aws_results.values())
        if any_aws_match:
            matched_refs = [r for r, v in aws_results.items() if v]
            if run_profile_screenshot:
                details["steps"].append(f"AWS Rekognition matched {matched_refs} -> running screenshot model")
                # screenshot_results = self._screenshot_checks_parallel([input_url] + matched_refs)
                screenshot_results = self._screenshot_checks_parallel([input_url])

                # Input screenshot check
                input_ss_label, _ = screenshot_results.get(input_url, (None, 0.0))
                valid_input_labels = is_valid_label(user_id, input_ss_label, screenshot_client_config)
                input_label = next(iter(valid_input_labels)) if valid_input_labels else None

                # Reference screenshot checks
                # ref_labels = {}
                # for u in matched_refs:
                #     lbl, _ = screenshot_results.get(u, (None, 0.0))
                #     valid_ref_labels = is_valid_label(user_id, lbl, screenshot_client_config)
                #     ref_labels[u] = next(iter(valid_ref_labels)) if valid_ref_labels else None

                valid_input = input_label and "Screenshot" in str(input_label)
                # valid_refs = any("Screenshot" in str(lbl) for lbl in ref_labels.values() if lbl)

                # if valid_input or valid_refs:
                if valid_input:
                    is_hand = self.detect_peace_sign(input_url)
                    if not is_hand:
                        details["steps"].append("Screenshot detected and hand not found -> PASS")
                        matched_URLS = {ref: True for ref in matched_refs}
                        return True, STATUS_CODES[911], "909", matched_URLS
                    else:
                        details["steps"].append("Screenshot detected and hand found -> FAIL")
                        matched_URLS = {ref: False for ref in matched_refs}
                        return True, STATUS_CODES[912], "912", matched_URLS
                
                details["steps"].append("No screenshot detected -> FAIL")
                matched_URLS = {ref: False for ref in matched_refs}
                return False, STATUS_CODES[910], "910", matched_URLS

            else:
                details["steps"].append("AWS match found but skipping screenshot validation for this user")
                return False, STATUS_CODES[907], "907", {ref: False for ref in matched_refs}


        # Else no AWS matches → PASS
        details["steps"].append("No AWS matches -> PASS")
        return True, STATUS_CODES[908], "908", {}



# ---------- Profile Picture ----------
# You need to provide a profile_checker that accepts a single url and returns (label, score).
# Example placeholder profile_checker (you should wrap your actual model function here):
def init_profile_predictor():
    global profile_predictor_loaded, profile_predictor
    """Lazy load the profile predictor only once."""
    if not profile_predictor_loaded:
        with _profile_predictor_lock:
            if not profile_predictor_loaded:  # double-check
                logger.info("Loading profile predictor...")
                profile_predictor = load_profile_model(0.5)
                profile_predictor_loaded = True
                logger.info("Profile predictor loaded successfully.")
    return profile_predictor

def _profile_model_check(url: str):
    """Run the profile model on a URL and return (label, score)."""
    profile_predictor = init_profile_predictor()
    result = test_profile_url(profile_predictor, url)
    # result is usually a dict of {label: score}
    if isinstance(result, dict) and result:
        top_class, score = get_top_prediction(result)
        return top_class, score
    return None, 0.0


# ---------- Screenshot Model ----------
# You need to provide a profile_checker that accepts a single url and returns (label, score).
# Example placeholder profile_checker (you should wrap your actual model function here):
def init_screenshot_predictor():
    global screenshot_predictor_loaded, screenshot_predictor
    """Lazy load the screenshot predictor only once."""
    if not screenshot_predictor_loaded:
        with _screenshot_predictor_lock:
            if not screenshot_predictor_loaded:  # double-check
                logger.info("Loading screenshot predictor...")
                screenshot_predictor = load_screenshot_model(0.5)
                screenshot_predictor_loaded = True
                logger.info("screenshot predictor loaded successfully.")
    return screenshot_predictor

def _screenshot_model_check(url: str):
    """Run the screenshot model on a URL and return (label, score)."""
    screenshot_predictor = init_screenshot_predictor()
    result = test_screenshot_url(screenshot_predictor, url)
    # result is usually a dict of {label: score}
    if isinstance(result, dict) and result:
        top_class, score = get_top_prediction(result)
        return top_class, score
    return None, 0.0

# Initialize embedder once (heavy op)
_embedder = InsightFaceEmbedder(model_name="buffalo_l", providers=["CPUExecutionProvider"], det_size=(640, 640))

# Create engine
engine = FaceMatchEngine(embedder=_embedder, profile_checker=_profile_model_check, screenshot_checker = _screenshot_model_check,max_threads=MAX_THREADS)

# # Example call
# if __name__ == "__main__":
#     input_url = "https://uploads.hoop.photo/file/hoop-uploads/2HczxvpFCGfJwZ1QnVb51kWc6F32/photos/01K53G4VV1MCETHDJVGEKY8R2Y.jpeg"
#     refs = [
#         "https://uploads.hoop.photo/file/hoop-uploads/Z34kbnvkWmMZWA5JZCeEqt3sOd82/photos/01K53GP7D7YQAGDQEKZHGJMHQC.jpeg"
#     ]
#     result_bool, debug_details = engine.run(input_url, refs)
#     print("PASS?" , result_bool)
#     import pprint
#     pprint.pprint(debug_details)
