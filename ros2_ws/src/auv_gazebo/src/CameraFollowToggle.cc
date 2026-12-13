#include "CameraFollowToggle.hh"

#include <sstream>

#include <gz/common/Console.hh>
#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/cameratrack.pb.h>
#include <gz/msgs/gui_camera.pb.h>
#include <gz/plugin/Register.hh>

namespace auv_gazebo
{
namespace
{
gz::math::Vector3d ParseVector3(const std::string &_text, const gz::math::Vector3d &_fallback)
{
  std::istringstream iss(_text);
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  if (iss >> x >> y >> z) {
    return gz::math::Vector3d(x, y, z);
  }
  return _fallback;
}

gz::math::Pose3d ParsePose(const std::string &_text, const gz::math::Pose3d &_fallback)
{
  std::istringstream iss(_text);
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double roll = 0.0;
  double pitch = 0.0;
  double yaw = 0.0;
  if (iss >> x >> y >> z >> roll >> pitch >> yaw) {
    return gz::math::Pose3d(x, y, z, roll, pitch, yaw);
  }
  return _fallback;
}
}  // namespace

CameraFollowToggle::CameraFollowToggle()
{
  this->trackPub_ = this->node_.Advertise<gz::msgs::CameraTrack>("/gui/track");
}

void CameraFollowToggle::LoadConfig(const tinyxml2::XMLElement *_pluginElem)
{
  if (this->title.empty()) {
    this->title = "Camera View";
  }
  if (!_pluginElem) {
    return;
  }
  if (auto elem = _pluginElem->FirstChildElement("target_name")) {
    if (elem->GetText()) {
      this->targetName_ = elem->GetText();
    }
  }
  if (auto elem = _pluginElem->FirstChildElement("follow_offset")) {
    if (elem->GetText()) {
      this->followOffset_ = ParseVector3(elem->GetText(), this->followOffset_);
    }
  }
  if (auto elem = _pluginElem->FirstChildElement("follow_pgain")) {
    double val = this->followPgain_;
    if (elem->QueryDoubleText(&val) == tinyxml2::XML_SUCCESS && val > 0.0) {
      this->followPgain_ = val;
    }
  }
  if (auto elem = _pluginElem->FirstChildElement("default_camera_pose")) {
    if (elem->GetText()) {
      this->defaultCameraPose_ = ParsePose(elem->GetText(), this->defaultCameraPose_);
    }
  }
}

bool CameraFollowToggle::Following() const
{
  return this->following_;
}

void CameraFollowToggle::toggleFollow()
{
  this->following_ = !this->following_;
  if (this->following_) {
    this->EnableThirdPersonFollow();
  } else {
    this->ResetToDefaultView();
  }
  emit this->FollowingChanged();
}

void CameraFollowToggle::EnableThirdPersonFollow()
{
  gz::msgs::CameraTrack trackMsg;
  trackMsg.set_track_mode(gz::msgs::CameraTrack::FOLLOW);
  trackMsg.mutable_follow_target()->set_name(this->targetName_);
  trackMsg.mutable_follow_offset()->set_x(this->followOffset_.X());
  trackMsg.mutable_follow_offset()->set_y(this->followOffset_.Y());
  trackMsg.mutable_follow_offset()->set_z(this->followOffset_.Z());
  trackMsg.set_follow_pgain(this->followPgain_);

  if (!this->trackPub_.Publish(trackMsg)) {
    gzwarn << "CameraFollowToggle: Failed to publish /gui/track follow message." << std::endl;
  } else {
    gzmsg << "CameraFollowToggle: Following '" << this->targetName_
          << "' in 3rd-person view." << std::endl;
  }
}

void CameraFollowToggle::ResetToDefaultView()
{
  gz::msgs::CameraTrack stopMsg;
  stopMsg.set_track_mode(gz::msgs::CameraTrack::NONE);
  this->trackPub_.Publish(stopMsg);

  gz::msgs::GUICamera req;
  req.set_name("user_camera");
  auto *pose = req.mutable_pose();
  const auto &pos = this->defaultCameraPose_.Pos();
  const auto &rot = this->defaultCameraPose_.Rot();
  pose->mutable_position()->set_x(pos.X());
  pose->mutable_position()->set_y(pos.Y());
  pose->mutable_position()->set_z(pos.Z());
  pose->mutable_orientation()->set_w(rot.W());
  pose->mutable_orientation()->set_x(rot.X());
  pose->mutable_orientation()->set_y(rot.Y());
  pose->mutable_orientation()->set_z(rot.Z());

  auto cb = [](const gz::msgs::Boolean &, const bool _result) {
    if (!_result) {
      gzwarn << "CameraFollowToggle: /gui/move_to/pose service call failed." << std::endl;
    }
  };
  this->node_.Request<gz::msgs::GUICamera, gz::msgs::Boolean>(
    "/gui/move_to/pose", req, cb);
  gzmsg << "CameraFollowToggle: Reset 3D View to default camera pose." << std::endl;
}
}  // namespace auv_gazebo

GZ_ADD_PLUGIN(
  auv_gazebo::CameraFollowToggle,
  gz::gui::Plugin)
