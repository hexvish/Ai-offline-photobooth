#!/usr/bin/env python
"""
Offline AI Photobooth — Desktop Application Bootstrap.
Executes fully offline with hardware-adaptive acceleration (< 4 GB VRAM in dev profile).
"""

import os
import sys

# Anchor working directory to project root
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Step 1: Enforce strict offline isolation before importing ML libraries
os.environ["HF_HOME"] = "models/hf_cache"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import yaml
from PySide6.QtWidgets import QApplication
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuickControls2 import QQuickStyle

from core.bridge import FrameImageProvider, PhotoboothBridge


def main():
    # Set modern customizable QML control style
    QQuickStyle.setStyle("Basic")

    # Load application configuration
    config_path = "config/app_config.yaml"
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    else:
        config = {"profile": "dev"}

    # Initialize Qt Application with Widgets support for native dialogs
    app = QApplication(sys.argv)
    app.setApplicationName("AI Photobooth")
    app.setOrganizationName("HistoricalArchives")

    # Initialize QML Application Engine
    engine = QQmlApplicationEngine()

    # Step 2: Register in-memory QQuickImageProvider under 'image://frames/<id>'
    image_provider = FrameImageProvider()
    engine.addImageProvider("frames", image_provider)

    # Step 3: Instantiate Bridge and expose to QML
    bridge = PhotoboothBridge(config=config, image_provider=image_provider)
    engine.rootContext().setContextProperty("bridge", bridge)

    # Step 4: Load Root QML Shell
    qml_path = os.path.abspath("ui/Main.qml")
    engine.load(qml_path)

    if not engine.rootObjects():
        print(f"Error: Failed to load QML root object from {qml_path}")
        sys.exit(-1)

    print("[Bootstrap] Offline AI Photobooth initialized successfully. Entering event loop.")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
