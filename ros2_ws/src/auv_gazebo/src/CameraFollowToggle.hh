#ifndef AUV_GAZEBO_CAMERA_FOLLOW_TOGGLE_HH_
#define AUV_GAZEBO_CAMERA_FOLLOW_TOGGLE_HH_

#include <memory>
#include <string>

#include <gz/gui/Plugin.hh>
#include <gz/math/Pose3.hh>
#include <gz/math/Vector3.hh>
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
  void EnableThirdPersonFollow();
  void ResetToDefaultView();

  gz::transport::Node node_;
  gz::transport::Node::Publisher trackPub_;
  bool following_{false};
  std::string targetName_{"bluerov2_heavy"};
  gz::math::Vector3d followOffset_{-2.5, 0.0, 0.8};
  double followPgain_{0.05};
  gz::math::Pose3d defaultCameraPose_{-0.8, -1.6, -2.9, 0.0, 0.22, 0.55};
};
}  // namespace auv_gazebo

#endif  // AUV_GAZEBO_CAMERA_FOLLOW_TOGGLE_HH_
