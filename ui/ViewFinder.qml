import QtQuick 2.15
import QtQuick.Controls 2.15

Item {
    id: root
    anchors.fill: parent

    property int countdownValue: 0
    property bool isCountingDown: false

    // Camera / Input Image Feed
    Image {
        id: cameraFeed
        anchors.fill: parent
        fillMode: Image.PreserveAspectCrop
        source: "image://frames/camera"
        cache: false

        Connections {
            target: bridge
            function onCameraFrameUpdated() {
                cameraFeed.source = ""
                cameraFeed.source = "image://frames/camera"
            }
        }
    }

    // Alignment guidelines overlay (only during live camera)
    Canvas {
        id: overlayCanvas
        anchors.fill: parent
        visible: bridge.sourceMode === "camera"
        onWidthChanged: requestPaint()
        onHeightChanged: requestPaint()

        onPaint: {
            var ctx = getContext("2d");
            ctx.clearRect(0, 0, width, height);

            var grad = ctx.createRadialGradient(width/2, height/2, height*0.3, width/2, height/2, width*0.7);
            grad.addColorStop(0, "rgba(0, 0, 0, 0.0)");
            grad.addColorStop(1, "rgba(0, 0, 0, 0.45)");
            ctx.fillStyle = grad;
            ctx.fillRect(0, 0, width, height);

            ctx.strokeStyle = "rgba(255, 255, 255, 0.25)";
            ctx.lineWidth = 1.5;
            ctx.setLineDash([6, 6]);

            var cx = width / 2;
            var cy = height * 0.45;
            var r = Math.min(width, height) * 0.22;

            ctx.beginPath();
            ctx.arc(cx, cy, r, 0, Math.PI * 2);
            ctx.stroke();

            ctx.beginPath();
            ctx.moveTo(cx, cy - r - 30);
            ctx.lineTo(cx, cy + r + 150);
            ctx.stroke();
            ctx.setLineDash([]);
        }
    }

    // Top Header Badge
    Rectangle {
        id: headerBadge
        anchors.top: parent.top
        anchors.topMargin: 20
        anchors.horizontalCenter: parent.horizontalCenter
        width: headerText.implicitWidth + 36
        height: 40
        radius: 20
        color: "#d918191c"
        border.color: "#3a3d45"
        border.width: 1

        Text {
            id: headerText
            anchors.centerIn: parent
            text: "HISTORICAL PHOTOBOOTH  •  1940s COMMITTEE"
            font.pixelSize: 12
            font.weight: Font.DemiBold
            font.letterSpacing: 2
            color: "#e6e8eb"
        }
    }

    // Input Source Toggle (Choose Photo / Live Camera)
    Row {
        id: inputSourceBar
        anchors.top: headerBadge.bottom
        anchors.topMargin: 12
        anchors.horizontalCenter: parent.horizontalCenter
        spacing: 12

        Rectangle {
            width: 140
            height: 36
            radius: 18
            color: bridge.sourceMode === "file" ? "#2a2d34" : "#1a1c20"
            border.color: bridge.sourceMode === "file" ? "#e0b04c" : "#3a3d45"
            border.width: 1

            Text {
                anchors.centerIn: parent
                text: "📁 Choose Photo"
                font.pixelSize: 12
                font.weight: Font.Medium
                color: bridge.sourceMode === "file" ? "#ffffff" : "#888888"
            }

            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: bridge.openFileDialog()
            }
        }

        Rectangle {
            width: 140
            height: 36
            radius: 18
            color: bridge.sourceMode === "camera" ? "#2a2d34" : "#1a1c20"
            border.color: bridge.sourceMode === "camera" ? "#e0b04c" : "#3a3d45"
            border.width: 1

            Text {
                anchors.centerIn: parent
                text: "📷 Live Camera"
                font.pixelSize: 12
                font.weight: Font.Medium
                color: bridge.sourceMode === "camera" ? "#ffffff" : "#888888"
            }

            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: bridge.switchToCamera()
            }
        }
    }

    // Attire Selector Pill: Gentleman | Auto | Lady
    Rectangle {
        id: attireDock
        anchors.bottom: captureDock.top
        anchors.bottomMargin: 20
        anchors.horizontalCenter: parent.horizontalCenter
        width: 310
        height: 42
        radius: 21
        color: "#d918191c"
        border.color: "#3a3d45"
        border.width: 1

        Row {
            anchors.centerIn: parent
            spacing: 4

            Repeater {
                model: [
                    { name: "👔 Gentleman", mode: "gentleman" },
                    { name: "✨ Auto",      mode: "auto" },
                    { name: "👗 Lady",       mode: "lady" }
                ]

                Rectangle {
                    width: 96
                    height: 34
                    radius: 17
                    color: bridge.attire === modelData.mode ? "#e0b04c" : "transparent"

                    Text {
                        anchors.centerIn: parent
                        text: modelData.name
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                        color: bridge.attire === modelData.mode ? "#111111" : "#cccccc"
                    }

                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: bridge.setAttireMode(modelData.mode)
                    }
                }
            }
        }
    }

    // Countdown Display
    Rectangle {
        id: countdownOverlay
        anchors.fill: parent
        color: "transparent"
        visible: isCountingDown

        Text {
            id: countdownText
            anchors.centerIn: parent
            text: countdownValue > 0 ? countdownValue : "READY!"
            font.pixelSize: 110
            font.bold: true
            color: "#ffffff"
            style: Text.Outline
            styleColor: "#000000"

            scale: 1.0
            ParallelAnimation {
                id: popAnim
                NumberAnimation { target: countdownText; property: "scale"; from: 1.5; to: 1.0; duration: 400; easing.type: Easing.OutBack }
            }
        }
    }

    Timer {
        id: countdownTimer
        interval: 1000
        repeat: true
        onTriggered: {
            countdownValue -= 1;
            popAnim.restart();
            if (countdownValue <= 0) {
                countdownTimer.stop();
                isCountingDown = false;
                flashAnim.start();
                bridge.capture("");
            }
        }
    }

    // Camera Flash effect
    Rectangle {
        id: flashEffect
        anchors.fill: parent
        color: "white"
        opacity: 0.0

        SequentialAnimation {
            id: flashAnim
            NumberAnimation { target: flashEffect; property: "opacity"; to: 0.95; duration: 80; easing.type: Easing.Linear }
            NumberAnimation { target: flashEffect; property: "opacity"; to: 0.0; duration: 350; easing.type: Easing.OutQuad }
        }
    }

    // Capture Button Dock
    Rectangle {
        id: captureDock
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 30
        anchors.horizontalCenter: parent.horizontalCenter
        width: 104
        height: 104
        radius: 52
        color: "transparent"
        border.color: Qt.rgba(1.0, 1.0, 1.0, 0.4)
        border.width: 3

        Rectangle {
            id: captureBtnInner
            anchors.centerIn: parent
            width: 86
            height: 86
            radius: 43
            color: btnMouse.pressed ? "#c49a45" : "#e0b04c"

            Text {
                anchors.centerIn: parent
                text: bridge.sourceMode === "file" ? "⚡" : "📷"
                font.pixelSize: 32
            }

            MouseArea {
                id: btnMouse
                anchors.fill: parent
                enabled: !isCountingDown
                cursorShape: Qt.PointingHandCursor
                onClicked: {
                    if (bridge.sourceMode === "file") {
                        // For loaded file, start processing immediately without countdown
                        bridge.capture("");
                    } else {
                        // Live camera countdown
                        countdownValue = 3;
                        isCountingDown = true;
                        popAnim.restart();
                        countdownTimer.start();
                    }
                }
            }
        }
    }
}
