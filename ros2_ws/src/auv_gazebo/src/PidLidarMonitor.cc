#include "PidLidarMonitor.hh"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <gz/common/Console.hh>
#include <gz/plugin/Register.hh>

namespace auv_gazebo
{
namespace
{
void PushSample(std::deque<double> &_dq, double _val, size_t _maxSize)
{
  if (_dq.size() >= _maxSize) {
    _dq.pop_front();
  }
  _dq.push_back(_val);
}

QVariantList ToVariantList(const std::deque<double> &_dq)
{
  QVariantList list;
  list.reserve(static_cast<int>(_dq.size()));
  for (double v : _dq) {
    list.append(v);
  }
  return list;
}
}  // namespace

PidLidarMonitor::PidLidarMonitor()
{
  this->node_.Subscribe("/bluerov2/pid/error", &PidLidarMonitor::OnPidError, this);
  this->node_.Subscribe("/bluerov2/pid/apf_force", &PidLidarMonitor::OnPidApf, this);
  this->node_.Subscribe("/bluerov2/pid/wrench", &PidLidarMonitor::OnPidWrench, this);
  this->node_.Subscribe("/bluerov2/lidar/points", &PidLidarMonitor::OnLidarPoints, this);
  this->node_.Subscribe("/bluerov2/lidar", &PidLidarMonitor::OnLidarScan, this);
  this->node_.Subscribe("/bluerov2/inspect_surface", &PidLidarMonitor::OnDefectSummary, this);

  connect(&this->timer_, &QTimer::timeout, this, &PidLidarMonitor::OnTick);
  this->timer_.start(100);  // 10 Hz GUI refresh
}

void PidLidarMonitor::LoadConfig(const tinyxml2::XMLElement * /*_pluginElem*/)
{
  if (this->title.empty()) {
    this->title = "Cascaded Pos→Vel & LiDAR 360";
  }
}

void PidLidarMonitor::OnPidError(const gz::msgs::Vector3d &_msg)
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  this->lastErrX_ = _msg.x();
  this->lastErrY_ = _msg.y();
  this->lastErrZ_ = _msg.z();
  PushSample(this->errXHist_, _msg.x(), kMaxHistory);
  PushSample(this->errYHist_, _msg.y(), kMaxHistory);
  PushSample(this->errZHist_, _msg.z(), kMaxHistory);
}

void PidLidarMonitor::OnPidApf(const gz::msgs::Vector3d &_msg)
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  double norm = std::sqrt(_msg.x() * _msg.x() + _msg.y() * _msg.y() + _msg.z() * _msg.z());
  this->lastApfNorm_ = norm;
  PushSample(this->apfHist_, norm, kMaxHistory);
}

void PidLidarMonitor::OnPidWrench(const gz::msgs::Vector3d &_msg)
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  double norm = std::sqrt(_msg.x() * _msg.x() + _msg.y() * _msg.y() + _msg.z() * _msg.z());
  this->lastWrenchNorm_ = norm;
  PushSample(this->wrenchHist_, norm, kMaxHistory);
}

void PidLidarMonitor::OnLidarPoints(const gz::msgs::PointCloudPacked &_msg)
{
  int offX = -1;
  int offY = -1;
  int offZ = -1;
  for (int i = 0; i < _msg.field_size(); ++i) {
    const auto &f = _msg.field(i);
    if (f.name() == "x") offX = static_cast<int>(f.offset());
    else if (f.name() == "y") offY = static_cast<int>(f.offset());
    else if (f.name() == "z") offZ = static_cast<int>(f.offset());
  }
  if (offX < 0 || offY < 0 || offZ < 0 || _msg.point_step() < 12) {
    return;
  }

  const std::string &buf = _msg.data();
  const size_t step = _msg.point_step();
  const size_t count = buf.size() / step;

  std::vector<double> bins(kNumRadarBins, -1.0);
  constexpr double kMinRange = 0.15;
  constexpr double kMaxRange = 12.0;
  constexpr double kPi = 3.14159265358979323846;
  const double binStep = (2.0 * kPi) / static_cast<double>(kNumRadarBins);
  double minDist = kMaxRange;

  for (size_t i = 0; i < count; ++i) {
    const char *ptr = buf.data() + i * step;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    std::memcpy(&x, ptr + offX, sizeof(float));
    std::memcpy(&y, ptr + offY, sizeof(float));
    std::memcpy(&z, ptr + offZ, sizeof(float));

    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
      continue;
    }
    double r3d = std::sqrt(static_cast<double>(x) * x + static_cast<double>(y) * y + static_cast<double>(z) * z);
    if (r3d < kMinRange || r3d > kMaxRange) {
      continue;
    }
    if (r3d < minDist) {
      minDist = r3d;
    }
    double r2d = std::hypot(static_cast<double>(x), static_cast<double>(y));
    double ang = std::atan2(static_cast<double>(y), static_cast<double>(x));
    int bin = static_cast<int>((ang + kPi) / binStep);
    if (bin < 0) bin = 0;
    if (bin >= static_cast<int>(kNumRadarBins)) bin = static_cast<int>(kNumRadarBins) - 1;
    if (bins[static_cast<size_t>(bin)] < 0.0 || r2d < bins[static_cast<size_t>(bin)]) {
      bins[static_cast<size_t>(bin)] = r2d;
    }
  }

  std::lock_guard<std::mutex> lock(this->mutex_);
  this->hasPointCloud_ = true;
  this->lidarAngleMin_ = -kPi;
  this->lidarAngleStep_ = binStep;
  this->lidarMaxRange_ = kMaxRange;
  this->lidarRanges_ = std::move(bins);
  this->minLidarDist_ = minDist;

  static bool loggedFirst = false;
  if (!loggedFirst) {
    gzmsg << "PidLidarMonitor: received /bluerov2/lidar/points (count="
          << count << ", minDist=" << minDist << " m)" << std::endl;
    loggedFirst = true;
  }
}

void PidLidarMonitor::OnLidarScan(const gz::msgs::LaserScan &_msg)
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  if (this->hasPointCloud_) {
    return;  // Prefer full 16-channel 3D PointCloud projection when available
  }
  this->lidarAngleMin_ = _msg.angle_min();
  this->lidarAngleStep_ = _msg.angle_step();
  this->lidarMaxRange_ = _msg.range_max() > 0.1 ? _msg.range_max() : 12.0;

  const int n = _msg.ranges_size();
  this->lidarRanges_.resize(static_cast<size_t>(n));
  double minDist = this->lidarMaxRange_;
  for (int i = 0; i < n; ++i) {
    double r = _msg.ranges(i);
    if (std::isfinite(r) && r >= _msg.range_min() && r <= this->lidarMaxRange_) {
      this->lidarRanges_[static_cast<size_t>(i)] = r;
      if (r < minDist) {
        minDist = r;
      }
    } else {
      this->lidarRanges_[static_cast<size_t>(i)] = -1.0;
    }
  }
  this->minLidarDist_ = minDist;
}

void PidLidarMonitor::OnDefectSummary(const gz::msgs::StringMsg &_msg)
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  if (!_msg.data().empty()) {
    this->latestDefectText_ = _msg.data();
  }
}

void PidLidarMonitor::OnTick()
{
  emit this->TelemetryUpdated();
}

QVariantList PidLidarMonitor::ErrXHistory() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return ToVariantList(this->errXHist_);
}

QVariantList PidLidarMonitor::ErrYHistory() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return ToVariantList(this->errYHist_);
}

QVariantList PidLidarMonitor::ErrZHistory() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return ToVariantList(this->errZHist_);
}

QVariantList PidLidarMonitor::WrenchNormHistory() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return ToVariantList(this->wrenchHist_);
}

QVariantList PidLidarMonitor::ApfNormHistory() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return ToVariantList(this->apfHist_);
}

QVariantList PidLidarMonitor::LidarRanges() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  QVariantList list;
  list.reserve(static_cast<int>(this->lidarRanges_.size()));
  for (double r : this->lidarRanges_) {
    list.append(r);
  }
  return list;
}

double PidLidarMonitor::LidarAngleMin() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return this->lidarAngleMin_;
}

double PidLidarMonitor::LidarAngleStep() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return this->lidarAngleStep_;
}

double PidLidarMonitor::LidarMaxRange() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return this->lidarMaxRange_;
}

double PidLidarMonitor::MinLidarDist() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return this->minLidarDist_;
}

double PidLidarMonitor::LastErrX() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return this->lastErrX_;
}

double PidLidarMonitor::LastErrY() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return this->lastErrY_;
}

double PidLidarMonitor::LastErrZ() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return this->lastErrZ_;
}

double PidLidarMonitor::LastWrenchNorm() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return this->lastWrenchNorm_;
}

double PidLidarMonitor::LastApfNorm() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return this->lastApfNorm_;
}

QString PidLidarMonitor::LatestDefectText() const
{
  std::lock_guard<std::mutex> lock(this->mutex_);
  return QString::fromStdString(this->latestDefectText_);
}
}  // namespace auv_gazebo

GZ_ADD_PLUGIN(
  auv_gazebo::PidLidarMonitor,
  gz::gui::Plugin)
