#ifndef AUV_GAZEBO_PID_LIDAR_MONITOR_HH_
#define AUV_GAZEBO_PID_LIDAR_MONITOR_HH_

#include <deque>
#include <mutex>
#include <string>
#include <vector>

#include <QString>
#include <QTimer>
#include <QVariantList>

#include <gz/gui/Plugin.hh>
#include <gz/msgs/laserscan.pb.h>
#include <gz/msgs/pointcloud_packed.pb.h>
#include <gz/msgs/stringmsg.pb.h>
#include <gz/msgs/vector3d.pb.h>
#include <gz/transport/Node.hh>

namespace auv_gazebo
{
class PidLidarMonitor : public gz::gui::Plugin
{
  Q_OBJECT
  Q_PROPERTY(QVariantList errXHistory READ ErrXHistory NOTIFY TelemetryUpdated)
  Q_PROPERTY(QVariantList errYHistory READ ErrYHistory NOTIFY TelemetryUpdated)
  Q_PROPERTY(QVariantList errZHistory READ ErrZHistory NOTIFY TelemetryUpdated)
  Q_PROPERTY(QVariantList wrenchNormHistory READ WrenchNormHistory NOTIFY TelemetryUpdated)
  Q_PROPERTY(QVariantList apfNormHistory READ ApfNormHistory NOTIFY TelemetryUpdated)
  Q_PROPERTY(QVariantList lidarRanges READ LidarRanges NOTIFY TelemetryUpdated)
  Q_PROPERTY(double lidarAngleMin READ LidarAngleMin NOTIFY TelemetryUpdated)
  Q_PROPERTY(double lidarAngleStep READ LidarAngleStep NOTIFY TelemetryUpdated)
  Q_PROPERTY(double lidarMaxRange READ LidarMaxRange NOTIFY TelemetryUpdated)
  Q_PROPERTY(double minLidarDist READ MinLidarDist NOTIFY TelemetryUpdated)
  Q_PROPERTY(double lastErrX READ LastErrX NOTIFY TelemetryUpdated)
  Q_PROPERTY(double lastErrY READ LastErrY NOTIFY TelemetryUpdated)
  Q_PROPERTY(double lastErrZ READ LastErrZ NOTIFY TelemetryUpdated)
  Q_PROPERTY(double lastWrenchNorm READ LastWrenchNorm NOTIFY TelemetryUpdated)
  Q_PROPERTY(double lastApfNorm READ LastApfNorm NOTIFY TelemetryUpdated)
  Q_PROPERTY(QString latestDefectText READ LatestDefectText NOTIFY TelemetryUpdated)

public:
  PidLidarMonitor();
  ~PidLidarMonitor() override = default;

  void LoadConfig(const tinyxml2::XMLElement *_pluginElem) override;

  QVariantList ErrXHistory() const;
  QVariantList ErrYHistory() const;
  QVariantList ErrZHistory() const;
  QVariantList WrenchNormHistory() const;
  QVariantList ApfNormHistory() const;
  QVariantList LidarRanges() const;
  double LidarAngleMin() const;
  double LidarAngleStep() const;
  double LidarMaxRange() const;
  double MinLidarDist() const;
  double LastErrX() const;
  double LastErrY() const;
  double LastErrZ() const;
  double LastWrenchNorm() const;
  double LastApfNorm() const;
  QString LatestDefectText() const;

signals:
  void TelemetryUpdated();

private:
  void OnPidError(const gz::msgs::Vector3d &_msg);
  void OnPidApf(const gz::msgs::Vector3d &_msg);
  void OnPidWrench(const gz::msgs::Vector3d &_msg);
  void OnLidarScan(const gz::msgs::LaserScan &_msg);
  void OnLidarPoints(const gz::msgs::PointCloudPacked &_msg);
  void OnDefectSummary(const gz::msgs::StringMsg &_msg);
  void OnTick();

  gz::transport::Node node_;
  QTimer timer_;
  mutable std::mutex mutex_;

  static constexpr size_t kMaxHistory = 100;
  static constexpr size_t kNumRadarBins = 360;
  std::deque<double> errXHist_;
  std::deque<double> errYHist_;
  std::deque<double> errZHist_;
  std::deque<double> wrenchHist_;
  std::deque<double> apfHist_;

  double lastErrX_{0.0};
  double lastErrY_{0.0};
  double lastErrZ_{0.0};
  double lastWrenchNorm_{0.0};
  double lastApfNorm_{0.0};

  bool hasPointCloud_{false};
  std::vector<double> lidarRanges_;
  double lidarAngleMin_{-3.14159265};
  double lidarAngleStep_{0.01745329};
  double lidarMaxRange_{12.0};
  double minLidarDist_{12.0};
  std::string latestDefectText_{"Scanning oil rig structure..."};
};
}  // namespace auv_gazebo

#endif  // AUV_GAZEBO_PID_LIDAR_MONITOR_HH_
