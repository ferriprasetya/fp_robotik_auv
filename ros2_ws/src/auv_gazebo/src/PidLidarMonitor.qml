import QtQuick 2.9
import QtQuick.Controls 2.2
import QtQuick.Layouts 1.3

Item {
  id: root
  // gz-gui8 (Humble/Jazzy + Harmonic) exposes `PidLidarMonitor`, while gz-gui10 (Lyrical/Jetty) uses `_PidLidarMonitor`.
  readonly property var monitor: (typeof _PidLidarMonitor !== "undefined") ? _PidLidarMonitor : PidLidarMonitor
  implicitWidth: 520
  implicitHeight: 260
  Layout.minimumWidth: 460
  Layout.minimumHeight: 230

  Timer {
    interval: 100
    running: true
    repeat: true
    onTriggered: {
      pidCanvas.requestPaint()
      lidarCanvas.requestPaint()
    }
  }

  ColumnLayout {
    anchors.fill: parent
    anchors.margins: 6
    spacing: 4

    RowLayout {
      Layout.fillWidth: true
      Layout.fillHeight: true
      spacing: 8

      // Left: Auto-scaled Live PID & APF Graph
      Rectangle {
        Layout.fillWidth: true
        Layout.fillHeight: true
        color: "#dd091b24"
        radius: 6
        border.color: "#334fc3f7"
        border.width: 1

        ColumnLayout {
          anchors.fill: parent
          anchors.margins: 6
          spacing: 3

          Text {
            text: "Cascaded Pos→Vel (eX/eY/eZ) & APF"
            color: "#81d4fa"
            font.pixelSize: 11
            font.bold: true
          }

          Canvas {
            id: pidCanvas
            Layout.fillWidth: true
            Layout.fillHeight: true

            onPaint: {
              var ctx = getContext("2d")
              var w = width
              var h = height
              if (w <= 0 || h <= 0) return
              ctx.clearRect(0, 0, w, h)

              // Zero line
              ctx.strokeStyle = "#44ffffff"
              ctx.lineWidth = 1
              ctx.beginPath()
              ctx.moveTo(0, h * 0.5)
              ctx.lineTo(w, h * 0.5)
              ctx.stroke()

              var ex = root.monitor.errXHistory
              var ey = root.monitor.errYHistory
              var ez = root.monitor.errZHistory
              var apf = root.monitor.apfNormHistory
              var wr = root.monitor.wrenchNormHistory

              // Auto-scale error axis down to 0.15 m so small steady-state oscillations are clearly visible
              var errScale = 0.15
              var allErrs = [ex, ey, ez]
              for (var k = 0; k < allErrs.length; k++) {
                var a = allErrs[k]
                if (!a) continue
                for (var j = 0; j < a.length; j++) {
                  var av = Math.abs(a[j])
                  if (av > errScale) errScale = av
                }
              }
              errScale *= 1.15

              function drawSeries(arr, color, scaleMax, centerZero) {
                if (!arr || arr.length < 2) return
                ctx.strokeStyle = color
                ctx.lineWidth = 1.8
                ctx.beginPath()
                for (var i = 0; i < arr.length; i++) {
                  var x = (i / Math.max(arr.length - 1, 1)) * w
                  var val = arr[i]
                  var norm = Math.max(-1.0, Math.min(1.0, val / scaleMax))
                  var y = centerZero
                    ? (h * 0.5 - norm * (h * 0.44))
                    : (h - Math.max(0.0, Math.min(1.0, val / scaleMax)) * (h * 0.88) - 4)
                  if (i === 0) ctx.moveTo(x, y)
                  else ctx.lineTo(x, y)
                }
                ctx.stroke()
              }

              drawSeries(wr, "#80deea", 100.0, false)
              drawSeries(ex, "#ff5252", errScale, true)
              drawSeries(ey, "#69f0ae", errScale, true)
              drawSeries(ez, "#40c4ff", errScale, true)
              drawSeries(apf, "#ffd740", 40.0, false)
            }
          }

          Text {
            text: "eX:" + root.monitor.lastErrX.toFixed(2)
                + " eY:" + root.monitor.lastErrY.toFixed(2)
                + " eZ:" + root.monitor.lastErrZ.toFixed(2)
                + " | W:" + root.monitor.lastWrenchNorm.toFixed(1)
                + " APF:" + root.monitor.lastApfNorm.toFixed(1) + "N"
            color: "#e0f7fa"
            font.pixelSize: 10
          }
        }
      }

      // Right: 360-deg LiDAR Radar (16-ring 3D projection)
      Rectangle {
        Layout.preferredWidth: 205
        Layout.fillHeight: true
        color: "#dd091b24"
        radius: 6
        border.color: "#334fc3f7"
        border.width: 1

        ColumnLayout {
          anchors.fill: parent
          anchors.margins: 6
          spacing: 3

          Text {
            text: "LiDAR 360° (min: " + root.monitor.minLidarDist.toFixed(2) + " m)"
            color: root.monitor.minLidarDist < 1.2 ? "#ff5252" : "#81d4fa"
            font.pixelSize: 11
            font.bold: true
          }

          Canvas {
            id: lidarCanvas
            Layout.fillWidth: true
            Layout.fillHeight: true

            onPaint: {
              var ctx = getContext("2d")
              var w = width
              var h = height
              if (w <= 0 || h <= 0) return
              ctx.clearRect(0, 0, w, h)

              var cx = w * 0.5
              var cy = h * 0.5
              var maxR = Math.min(w, h) * 0.45
              var rangeMax = root.monitor.lidarMaxRange

              function drawRing(meters, color) {
                var rr = (meters / rangeMax) * maxR
                if (rr <= maxR) {
                  ctx.strokeStyle = color
                  ctx.lineWidth = 1
                  ctx.beginPath()
                  ctx.arc(cx, cy, rr, 0, 2 * Math.PI)
                  ctx.stroke()
                }
              }
              drawRing(1.2, "#aaFF5252")
              drawRing(4.0, "#444fc3f7")
              drawRing(8.0, "#334fc3f7")

              ctx.fillStyle = "#ffffff"
              ctx.beginPath()
              ctx.arc(cx, cy, 3.5, 0, 2 * Math.PI)
              ctx.fill()

              var ranges = root.monitor.lidarRanges
              var aMin = root.monitor.lidarAngleMin
              var aStep = root.monitor.lidarAngleStep
              if (ranges && ranges.length > 0) {
                for (var i = 0; i < ranges.length; i++) {
                  var r = ranges[i]
                  if (r <= 0) continue
                  var ang = aMin + i * aStep
                  var px = cx - Math.sin(ang) * (r / rangeMax) * maxR
                  var py = cy - Math.cos(ang) * (r / rangeMax) * maxR
                  ctx.fillStyle = r < 1.2 ? "#ff5252" : (r < 4.0 ? "#ffd740" : "#00e5ff")
                  ctx.fillRect(px - 1.5, py - 1.5, 3, 3)
                }
              }
            }
          }
        }
      }
    }

    // Bottom bar: Live defect detection readout (LiDAR + Camera)
    Rectangle {
      Layout.fillWidth: true
      Layout.preferredHeight: 22
      color: "#dd091b24"
      radius: 4
      border.color: "#334fc3f7"
      border.width: 1

      Text {
        anchors.fill: parent
        anchors.leftMargin: 8
        anchors.rightMargin: 8
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
        text: "Defect: " + root.monitor.latestDefectText
        color: root.monitor.latestDefectText.indexOf("CRACK") >= 0 ? "#ff8a80" :
               (root.monitor.latestDefectText.indexOf("CORROSION") >= 0 ? "#ffd180" : "#b2ebf2")
        font.pixelSize: 10
        font.bold: true
      }
    }
  }
}
