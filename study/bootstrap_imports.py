"""Load unchanged bundled algorithms without importing a historical package."""
from contextlib import contextmanager
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
_CFG_LOCK = threading.RLock()

def bootstrap_vendor():
    for name in ("core", "ers", "imodels"):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(VENDOR):
                raise RuntimeError("Historical or external module already loaded: " + name)
    for path in (VENDOR, VENDOR / "third_party" / "imodels_src"):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    return VENDOR

@contextmanager
def cega_config(features, shap_threshold):
    """Restore legacy globals and serialize callers of those globals."""
    bootstrap_vendor()
    from core.config_loader import CFG
    with _CFG_LOCK:
        previous_features = CFG.RAW_FEATURES
        previous_threshold = CFG.PRIMARY_SHAP_THRESHOLD
        CFG.RAW_FEATURES = list(features)
        CFG.PRIMARY_SHAP_THRESHOLD = float(shap_threshold)
        try:
            yield CFG
        finally:
            CFG.RAW_FEATURES = previous_features
            CFG.PRIMARY_SHAP_THRESHOLD = previous_threshold
