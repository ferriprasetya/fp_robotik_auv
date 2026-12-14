#include "CameraFollowToggle.hh"

#include <algorithm>
#include <cmath>
#include <sstream>

#include <gz/common/Console.hh>
#include <gz/msgs/boolean.pb.h>
#ifdef AUV_USE_CAMERA_TRACK_TOPIC
#include <gz/msgs/cameratrack.pb.h>
#endif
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
  this->followTimer_.setInterval(50);  // 20 Hz smooth 3rd-person camera update
  QObject::connect(&this->followTimer_, &QTimer::timeout, this, [this]() {
#ifdef AUV_USE_CAMERA_TRACK_TOPIC
    if (this->trackPublisher_.HasConnections()) {
      this->followTimer_.stop();
      this->EnableThirdPersonFollow();
    }
#else
    this->UpdateFollowCamera();
#endif
  });
}

void CameraFollowToggle::LoadConfig(const tinyxml2::XMLElement *_pluginElem)
{
  if (this->title.empty()) {
    this->title = "Camera View";
  }
  if (_pluginElem) {
    if (auto elem = _pluginElem->FirstChildElement("follow_on_start")) {
      elem->QueryBoolText(&this->following_);
    }
    if (auto elem = _pluginElem->FirstChildElement("world_name")) {
      if (elem->GetText()) {
        this->worldName_ = elem->GetText();
      }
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
        this->followPgain_ = std::clamp(val, 0.05, 1.0);
      }
    }
    if (auto elem = _pluginElem->FirstChildElement("default_camera_pose")) {
      if (elem->GetText()) {
        this->defaultCameraPose_ = ParsePose(elem->GetText(), this->defaultCameraPose_);
      }
    }
  }

#ifdef AUV_USE_CAMERA_TRACK_TOPIC
  // Harmonic animates each move_to/pose request. Use its render-side tracker
  // for continuous following and reserve move_to/pose for the reset.
  this->trackPublisher_ = this->node_.Advertise<gz::msgs::CameraTrack>("/gui/track");
#else
  const std::string poseTopic = "/world/" + this->worldName_ + "/dynamic_pose/info";
  if (!this->node_.Subscribe(poseTopic, &CameraFollowToggle::OnDynamicPose, this)) {
    gzerr << "CameraFollowToggle: Failed to subscribe to " << poseTopic << std::endl;
  } else {
    gzmsg << "CameraFollowToggle: Subscribed to " << poseTopic
          << " for target '" << this->targetName_ << "'." << std::endl;
  }
#endif
  if (this->following_) {
#ifdef AUV_USE_CAMERA_TRACK_TOPIC
    this->followTimer_.start();
#else
    this->EnableThirdPersonFollow();
#endif
  }
}

void CameraFollowToggle::OnDynamicPose(const gz::msgs::Pose_V &_msg)
{
  for (int i = 0; i < _msg.pose_size(); ++i) {
    const auto &p = _msg.pose(i);
    if (p.name() == this->targetName_) {
      std::lock_guard<std::mutex> lock(this->poseMutex_);
      this->latestRobotPose_.Set(
        gz::math::Vector3d(p.position().x(), p.position().y(), p.position().z()),
        gz::math::Quaterniond(
          p.orientation().w(), p.orientation().x(), p.orientation().y(), p.orientation().z()));
      this->hasRobotPose_ = true;
      break;
    }
  }
}

bool CameraFollowToggle::Following() const
{
  return this->following_;
}

void CameraFollowToggle::toggleFollow()
{
#ifdef AUV_USE_CAMERA_TRACK_TOPIC
  if (!this->following_ && !this->trackPublisher_.HasConnections()) {
    gzwarn << "CameraFollowToggle: Gazebo camera tracker is not ready." << std::endl;
    return;
  }
#endif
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
#ifdef AUV_USE_CAMERA_TRACK_TOPIC
  gz::msgs::CameraTrack track;
  track.set_track_mode(gz::msgs::CameraTrack::FOLLOW);
  track.mutable_follow_target()->set_name(this->targetName_);
  auto *offset = track.mutable_follow_offset();
  offset->set_x(this->followOffset_.X());
  offset->set_y(this->followOffset_.Y());
  offset->set_z(this->followOffset_.Z());
  track.set_follow_pgain(this->followPgain_);
  track.set_track_pgain(this->followPgain_);
  this->trackPublisher_.Publish(track);
#else
  this->firstFollowTick_ = true;
  this->UpdateFollowCamera();
  this->followTimer_.start();
#endif
  gzmsg << "CameraFollowToggle: Following '" << this->targetName_
        << "' in 3rd-person view." << std::endl;
}

void CameraFollowToggle::UpdateFollowCamera()
{
  gz::math::Pose3d robotPose;
  {
    std::lock_guard<std::mutex> lock(this->poseMutex_);
    if (!this->hasRobotPose_) {
      return;
    }
    robotPose = this->latestRobotPose_;
  }

  // Place camera behind and above robot using yaw-only frame (stable against wave roll/pitch)
  const double robotYaw = robotPose.Rot().Yaw();
  const gz::math::Quaterniond yawQuat(0.0, 0.0, robotYaw);
  const gz::math::Vector3d desiredPos =
    robotPose.Pos() + yawQuat.RotateVector(this->followOffset_);

  if (this->firstFollowTick_) {
    this->smoothedCamPos_ = desiredPos;
    this->firstFollowTick_ = false;
  } else {
    const double alpha = std::clamp(this->followPgain_ * 3.0, 0.12, 0.6);
    this->smoothedCamPos_ =
      this->smoothedCamPos_ + (desiredPos - this->smoothedCamPos_) * alpha;
  }

  // Aim camera directly at the robot
  const gz::math::Vector3d dir = robotPose.Pos() - this->smoothedCamPos_;
  const double camYaw = std::atan2(dir.Y(), dir.X());
  const double horiz = std::hypot(dir.X(), dir.Y());
  const double camPitch = -std::atan2(dir.Z(), std::max(horiz, 1e-6));
  const gz::math::Pose3d camPose(
    this->smoothedCamPos_, gz::math::Quaterniond(0.0, camPitch, camYaw));

  this->SendCameraPose(camPose);
}

void CameraFollowToggle::ResetToDefaultView()
{
  this->followTimer_.stop();
#ifdef AUV_USE_CAMERA_TRACK_TOPIC
  gz::msgs::CameraTrack track;
  track.set_track_mode(gz::msgs::CameraTrack::NONE);
  this->trackPublisher_.Publish(track);
#else
  this->followTimer_.stop();
#endif
  this->SendCameraPose(this->defaultCameraPose_);
  gzmsg << "CameraFollowToggle: Reset 3D View to default camera pose." << std::endl;
}

void CameraFollowToggle::SendCameraPose(const gz::math::Pose3d &_pose)
{
  gz::msgs::GUICamera req;
  req.set_name("user_camera");
  auto *pose = req.mutable_pose();
  const auto &pos = _pose.Pos();
  const auto &rot = _pose.Rot();
  pose->mutable_position()->set_x(pos.X());
  pose->mutable_position()->set_y(pos.Y());
  pose->mutable_position()->set_z(pos.Z());
  pose->mutable_orientation()->set_w(rot.W());
  pose->mutable_orientation()->set_x(rot.X());
  pose->mutable_orientation()->set_y(rot.Y());
  pose->mutable_orientation()->set_z(rot.Z());

  auto cb = [](const gz::msgs::Boolean &, const bool) {};
  this->node_.Request<gz::msgs::GUICamera, gz::msgs::Boolean>(
    "/gui/move_to/pose", req, cb);
}
}  // namespace auv_gazebo

GZ_ADD_PLUGIN(
  auv_gazebo::CameraFollowToggle,
  gz::gui::Plugin)
