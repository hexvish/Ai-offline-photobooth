import sys
import os
import yaml
import time

# Anchor working directory to project root
os.chdir(os.path.dirname(os.path.abspath(__file__)))

os.environ["QT_QPA_PLATFORM"] = "offscreen"  # Headless test mode
os.environ["HF_HOME"] = "models/hf_cache"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from PySide6.QtWidgets import QApplication
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuickControls2 import QQuickStyle
from PySide6.QtCore import QCoreApplication

from core.bridge import FrameImageProvider, PhotoboothBridge

def test_qml_load():
    QQuickStyle.setStyle("Basic")

    with open("config/app_config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    engine = QQmlApplicationEngine()
    provider = FrameImageProvider()
    engine.addImageProvider("frames", provider)

    bridge = PhotoboothBridge(config=config, image_provider=provider)
    engine.rootContext().setContextProperty("bridge", bridge)

    qml_file = os.path.abspath("ui/Main.qml")
    engine.load(qml_file)

    root_objs = engine.rootObjects()
    assert len(root_objs) > 0, "Failed to load Main.qml - rootObjects empty"
    print("✅ QML Load Verification: Main.qml loaded successfully! Root object:", root_objs[0])

    QCoreApplication.processEvents()

    # Load sample input image with a real human face so pipeline runs to completion
    assert os.path.exists("sample_input.jpg"), "sample_input.jpg missing"
    bridge.loadInputImage("sample_input.jpg")
    QCoreApplication.processEvents()

    # Test state transition
    print("  -> Initial status:", bridge.status)
    assert bridge.status == "viewfinder"

    # Test trigger capture
    print("  -> Triggering capture with sample input...")
    bridge.capture("config/scenarios/drafting_committee.yaml")
    print("  -> Status during processing:", bridge.status)
    assert bridge.status == "processing"

    # Wait for background QThread completion (SD 1.5 inpainting takes ~14-20s)
    if bridge.worker:
        bridge.worker.wait(60000)

    # Process events so finished signal callbacks execute
    for _ in range(10):
        QCoreApplication.processEvents()
        time.sleep(0.05)

    print("  -> Status after completion:", bridge.status)
    assert bridge.status == "result"
    assert provider.get_frame("result") is not None
    print("  -> Result frame stored in provider:", provider.get_frame("result").shape)

    # Test retake
    bridge.retake()
    QCoreApplication.processEvents()
    print("  -> Status after retake:", bridge.status)
    assert bridge.status == "viewfinder"

    print("✅ Full QML + Bridge State Machine Verification: PASS")

if __name__ == "__main__":
    test_qml_load()
