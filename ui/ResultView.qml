import QtQuick 2.15
import QtQuick.Controls 2.15
import QtQuick.Layouts 1.15

Item {
    id: root
    anchors.fill: parent

    // Result Image Frame Container
    Rectangle {
        id: photoContainer
        anchors.centerIn: parent
        anchors.verticalCenterOffset: -30
        width: Math.min(parent.width * 0.82, parent.height * 1.15)
        height: Math.min(parent.height * 0.76, parent.width * 0.6)
        color: "#ede9e1" // Archival matte cardstock border
        radius: 4

        // Border shadow
        border.color: "#3a342d"
        border.width: 1

        Image {
            id: resultImage
            anchors.fill: parent
            anchors.margins: 16
            fillMode: Image.PreserveAspectFit
            source: "image://frames/result"
            cache: false

            Connections {
                target: bridge
                function onResultUpdated() {
                    resultImage.source = ""
                    resultImage.source = "image://frames/result"
                }
            }
        }

        // Archival Stamp Label
        Text {
            anchors.bottom: parent.bottom
            anchors.right: parent.right
            anchors.margins: 8
            text: "DRAFTING COMMITTEE ARCHIVES • 1948"
            font.pixelSize: 10
            font.letterSpacing: 1.5
            color: "#6b6255"
        }
    }

    // Action Control Bar
    RowLayout {
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 32
        anchors.horizontalCenter: parent.horizontalCenter
        spacing: 24

        // Retake Button
        Button {
            id: retakeBtn
            implicitWidth: 150
            implicitHeight: 48
            text: "↺  Retake"
            font.pixelSize: 15
            font.weight: Font.DemiBold

            contentItem: Text {
                text: retakeBtn.text
                font: retakeBtn.font
                color: "#e6e8eb"
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
            }

            background: Rectangle {
                radius: 24
                color: retakeBtn.down ? "#2a2d33" : "#363a42"
                border.color: "#4f5460"
                border.width: 1
            }

            onClicked: {
                bridge.retake();
            }
        }

        // Print / Save Button
        Button {
            id: printBtn
            implicitWidth: 160
            implicitHeight: 48
            text: "🖨️  Print Photo"
            font.pixelSize: 15
            font.weight: Font.DemiBold

            contentItem: Text {
                text: printBtn.text
                font: printBtn.font
                color: "#18191c"
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
            }

            background: Rectangle {
                radius: 24
                color: printBtn.down ? "#c49a45" : "#e0b04c"
            }

            onClicked: {
                bridge.printPhoto();
            }
        }
    }
}
