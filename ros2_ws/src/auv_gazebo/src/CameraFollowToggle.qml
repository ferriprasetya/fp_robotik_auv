import QtQuick 2.9
import QtQuick.Controls 2.2
import QtQuick.Layouts 1.3

Item {
  id: root
  // gz-gui8 (Jazzy/Harmonic) exposes `CameraFollowToggle`, while gz-gui10 (Lyrical/Jetty) uses `_CameraFollowToggle`.
  readonly property var ctrl: (typeof _CameraFollowToggle !== "undefined") ? _CameraFollowToggle : CameraFollowToggle
  implicitWidth: 230
  implicitHeight: 52
  Layout.minimumWidth: 230
  Layout.minimumHeight: 52

  Button {
    id: followBtn
    anchors.fill: parent
    anchors.margins: 6
    checkable: true
    checked: root.ctrl.following
    text: root.ctrl.following ? "3rd Person: ON (Reset)" : "Follow Robot (3rd Person)"
    leftPadding: 12
    rightPadding: 12
    font.pixelSize: 12
    font.bold: true

    contentItem: Text {
      text: followBtn.text
      font: followBtn.font
      color: "#FFFFFF"
      horizontalAlignment: Text.AlignHCenter
      verticalAlignment: Text.AlignVCenter
      elide: Text.ElideRight
    }

    background: Rectangle {
      radius: 6
      color: root.ctrl.following
        ? (followBtn.down ? "#D84315" : (followBtn.hovered ? "#FF7043" : "#FF5722"))
        : (followBtn.down ? "#01579B" : (followBtn.hovered ? "#039BE5" : "#0277BD"))
      border.color: "#FFFFFF"
      border.width: 1
    }

    onClicked: root.ctrl.toggleFollow()
  }
}
