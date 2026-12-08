import QtQuick 2.15
import QtQuick.Controls 2.15
import QtQuick.Layouts 1.15

ApplicationWindow {
    id: window
    visible: true
    width: 1280
    height: 800
    minimumWidth: 960
    minimumHeight: 640
    title: "Offline AI Photobooth — Historical Composite"
    color: "#121214"

    // View Switching Loader
    Item {
        id: contentArea
        anchors.fill: parent

        ViewFinder {
            id: viewFinder
            anchors.fill: parent
            visible: bridge.status === "viewfinder" || bridge.status === "processing"
        }

        ResultView {
            id: resultView
            anchors.fill: parent
            visible: bridge.status === "result"
        }
    }

    // Modal Processing Dialog Overlay
    Rectangle {
        id: processingOverlay
        anchors.fill: parent
        color: Qt.rgba(0.04, 0.04, 0.05, 0.88)
        visible: bridge.status === "processing"

        // Prevent click-through
        MouseArea {
            anchors.fill: parent
            onClicked: {}
        }

        ColumnLayout {
            anchors.centerIn: parent
            spacing: 24
            width: 480

            // Animated Gear / Reticle Symbol
            Text {
                id: spinnerSymbol
                Layout.alignment: Qt.AlignHCenter
                text: "⚙"
                font.pixelSize: 48
                color: "#e0b04c"

                RotationAnimation on rotation {
                    loops: Animation.Infinite
                    from: 0
                    to: 360
                    duration: 2500
                    running: bridge.status === "processing"
                }
            }

            // Title
            Text {
                Layout.alignment: Qt.AlignHCenter
                text: "HISTORICAL TRANSFORMATION"
                font.pixelSize: 18
                font.weight: Font.Bold
                font.letterSpacing: 3
                color: "#f0f2f5"
            }

            // Real-time stage description from worker
            Text {
                Layout.alignment: Qt.AlignHCenter
                text: bridge.progressText
                font.pixelSize: 14
                color: "#9da3ae"
            }

            // Styled Progress Bar
            ProgressBar {
                id: progressBar
                Layout.fillWidth: true
                Layout.preferredHeight: 8
                from: 0.0
                to: 1.0
                value: bridge.progress

                background: Rectangle {
                    implicitWidth: 400
                    implicitHeight: 8
                    color: "#252830"
                    radius: 4
                }

                contentItem: Item {
                    implicitWidth: 400
                    implicitHeight: 8

                    Rectangle {
                        width: progressBar.visualPosition * parent.width
                        height: parent.height
                        radius: 4
                        gradient: Gradient {
                            orientation: Gradient.Horizontal
                            GradientStop { position: 0.0; color: "#e0b04c" }
                            GradientStop { position: 1.0; color: "#f3c76d" }
                        }
                    }
                }
            }

            // Percentage
            Text {
                Layout.alignment: Qt.AlignHCenter
                text: Math.round(bridge.progress * 100) + "%"
                font.pixelSize: 13
                font.weight: Font.DemiBold
                color: "#727885"
            }
        }
    }

    // Error Toast / Banner (Issue #26)
    Rectangle {
        id: errorBanner
        anchors.top: parent.top
        anchors.topMargin: 20
        anchors.horizontalCenter: parent.horizontalCenter
        width: Math.min(window.width * 0.8, errorText.implicitWidth + 48)
        height: 48
        radius: 24
        color: "#991b1b"
        border.color: "#ef4444"
        border.width: 1
        visible: opacity > 0.0
        opacity: 0.0
        z: 99

        property string message: ""

        Text {
            id: errorText
            anchors.centerIn: parent
            text: "⚠️  " + errorBanner.message
            font.pixelSize: 13
            font.weight: Font.DemiBold
            color: "#ffffff"
        }

        SequentialAnimation {
            id: errorAnim
            NumberAnimation { target: errorBanner; property: "opacity"; to: 1.0; duration: 250; easing.type: Easing.OutCubic }
            PauseAnimation { duration: 4500 }
            NumberAnimation { target: errorBanner; property: "opacity"; to: 0.0; duration: 400; easing.type: Easing.InCubic }
        }
    }

    Connections {
        target: bridge
        function onErrorOccurred(errMsg) {
            errorBanner.message = errMsg;
            errorAnim.restart();
        }
    }

    // Diagnostics / 60 FPS Monitor Overlay (Verification Gate V4)
    Rectangle {
        id: diagnosticsPill
        anchors.top: parent.top
        anchors.right: parent.right
        anchors.margins: 16
        width: 100
        height: 28
        radius: 14
        color: Qt.rgba(0.0, 0.0, 0.0, 0.65)
        border.color: "#303238"
        border.width: 1

        property int frameCounter: 0
        property real currentFps: 60.0

        Text {
            anchors.centerIn: parent
            text: diagnosticsPill.currentFps.toFixed(0) + " FPS"
            font.pixelSize: 11
            font.weight: Font.Bold
            color: diagnosticsPill.currentFps >= 45 ? "#4ade80" : "#f87171"
        }

        Timer {
            interval: 1000
            repeat: true
            running: true
            onTriggered: {
                diagnosticsPill.currentFps = diagnosticsPill.frameCounter;
                diagnosticsPill.frameCounter = 0;
            }
        }
    }

    // Continuous Frame Render Hook to measure true QML frame rate
    Canvas {
        id: frameTicker
        anchors.fill: parent
        renderTarget: Canvas.FramebufferObject
        onPaint: {
            diagnosticsPill.frameCounter++;
        }
    }

    Timer {
        interval: 16 // Request frame every 16ms (~60Hz)
        repeat: true
        running: true
        onTriggered: frameTicker.requestPaint()
    }
}
