#ifndef AUV_GAZEBO_CAMERA_FOLLOW_TOGGLE_HH_
#define AUV_GAZEBO_CAMERA_FOLLOW_TOGGLE_HH_

#include <memory>
#include <mutex>
#include <string>

#include <QTimer>

#include <gz/gui/Plugin.hh>
#include <gz/math/Pose3.hh>
#include <gz/math/Vector3.hh>
#include <gz/msgs/pose_v.pb.h>
#include <gz/transport/Node.hh>

namespace auv_gazebo
{
class CameraFollowToggle : public gz::gui::Plugin
{
  Q_OBJECT
  Q_PROPERTY(bool following READ Following NOTIFY FollowingChanged)

public:
  CameraFollowToggle();
  ~CameraFollowToggle() override = default;

  void LoadConfig(const tinyxml2::XMLElement *_pluginElem) override;

  bool Following() const;

  Q_INVOKABLE void toggleFollow();

signals:
  void FollowingChanged();

private:
  void OnDynamicPose(const gz::msgs::Pose_V &_msg);
  void UpdateFollowCamera();
  void SendCameraPose(const gz::math::Pose3d &_pose);
  void EnableThirdPersonFollow();
  void ResetToDefaultView();

  gz::transport::Node node_;
#ifdef AUV_USE_CAMERA_TRACK_TOPIC
  gz::transport::Node::Publisher trackPublisher_;
#endif
  QTimer followTimer_;
  std::mutex poseMutex_;
  gz::math::Pose3d latestRobotPose_;
  gz::math::Vector3d smoothedCamPos_;
  bool hasRobotPose_{false};
  bool firstFollowTick_{true};
  bool following_{false};
  std::string worldName_{"submerged_pier_inspection"};
  std::string targetName_{"bluerov2_heavy"};
  gz::math::Vector3d followOffset_{-2.5, 0.0, 0.8};
  double followPgain_{0.25};
  gz::math::Pose3d defaultCameraPose_{-0.8, -1.6, -2.9, 0.0, 0.22, 0.55};
};
}  // namespace auv_gazebo

#endif  // AUV_GAZEBO_CAMERA_FOLLOW_TOGGLE_HH_
