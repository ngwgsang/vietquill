import os
import shutil
import subprocess
import urllib.request

try:
    import py_vncorenlp
except ImportError:
    py_vncorenlp = None

DEFAULT_VNCORENLP_DIR = os.path.join(os.path.expanduser("~"), ".cache", "vncorenlp")
_VNCORENLP_BASE_URL = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/"
# Only the files needed by the word segmenter (py_vncorenlp.download_model relies on
# wget and also fetches the large POS/NER/parsing models).
_VNCORENLP_WSEG_FILES = [
    "VnCoreNLP-1.2.jar",
    "models/wordsegmenter/vi-vocab",
    "models/wordsegmenter/wordsegmenter.rdr",
]

# VnCoreNLP runs on a JVM that can only be started once per process,
# so the segmenter is shared across all metric instances.
_vncorenlp_segmenter = None


def _download_vncorenlp_wseg(save_dir):
    for rel_path in _VNCORENLP_WSEG_FILES:
        dest = os.path.join(save_dir, *rel_path.split("/"))
        if os.path.exists(dest):
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = dest + ".part"
        urllib.request.urlretrieve(_VNCORENLP_BASE_URL + rel_path, tmp)
        os.replace(tmp, dest)


def _ensure_java_home():
    """pyjnius needs JAVA_HOME; derive it from `java` on PATH when it is not set."""
    if os.environ.get("JAVA_HOME") or shutil.which("java") is None:
        return
    res = subprocess.run(
        ["java", "-XshowSettings:properties", "-version"],
        capture_output=True, text=True,
    )
    for line in res.stderr.splitlines():
        if "java.home" in line:
            os.environ["JAVA_HOME"] = line.split("=", 1)[1].strip()
            return


def _get_vncorenlp_segmenter(save_dir):
    global _vncorenlp_segmenter
    if _vncorenlp_segmenter is None:
        if py_vncorenlp is None:
            raise ImportError(
                "py_vncorenlp is not installed. "
                "Run: pip install py-vncorenlp (requires Java)"
            )
        save_dir = os.path.abspath(save_dir)
        # py_vncorenlp changes the working directory while loading, restore it afterwards
        cwd = os.getcwd()
        try:
            _ensure_java_home()
            _download_vncorenlp_wseg(save_dir)
            _vncorenlp_segmenter = py_vncorenlp.VnCoreNLP(
                annotators=["wseg"], save_dir=save_dir
            )
        finally:
            os.chdir(cwd)
    return _vncorenlp_segmenter


def vncorenlp_tokenize(text, save_dir=DEFAULT_VNCORENLP_DIR):
    """
    Word-segment text with VnCoreNLP, returning tokens with compound words joined by "_".
    """
    segmenter = _get_vncorenlp_segmenter(save_dir)
    return " ".join(segmenter.word_segment(text)).split()


def vncorenlp_segment(text, save_dir=DEFAULT_VNCORENLP_DIR):
    """
    Word-segment text with VnCoreNLP, returning a string with compound words joined by "_"
    (the input format PhoBERT was pre-trained on).
    """
    return " ".join(vncorenlp_tokenize(text, save_dir))
